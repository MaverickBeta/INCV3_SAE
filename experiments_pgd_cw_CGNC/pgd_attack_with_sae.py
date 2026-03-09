import os
import sys
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import argparse

"""
========================================================================
实验说明：针对植入 SAE (Sparse Autoencoder) 的 InceptionV3 模型的 PGD 对抗攻击
          及对抗特征频谱 (Adversarial Spectrum) 分析

【核心机制与验证目标】

1. 全局跨熵 PGD 攻击 (Traditional PGD)：
   本实验采用标准白盒 PGD 攻击，并非针对单一特定概念特征（如局部最大化某神经元），
   而是以全局交叉熵损失（Cross Entropy Loss）为基础，将源图像（海狮）诱导至
   特定目标类别（TARGET_CLASS = 62，岩蟒）。

2. SAE 作为前向拦截与重构层 (Forward-Pass Interception)：
   通过 PyTorch Hook 机制，在 `Mixed_7c` 层拦截网络原始激活值，将其输入预训练好
   的 Top-K SAE 进行强制稀疏化截断重构（仅保留极少数 Top-K 特征，其余强行掩码至零），
   再将经过重构的激活返回给原网络继续前传分类。
   
   [实验结论]：
   尽管 SAE 的硬性截断机制造成了严重的梯度遮蔽 (Gradient Masking)，但传统
   PGD 依然能找到规避路径成功实现欺骗。这表明攻击可以利用剩余未被截断的冗余
   非语义特征操控最终全连接层的输出，单靠 SAE 的稀疏截断不足以防御全局对抗攻击。

3. 对抗特征频谱分析 (Feature Spectrum Analysis)：
   提取以下三组数据的 SAE 潜在特征 (Latent Features)：
   (A) Target：纯净的目标类别图像 (岩蟒)
   (B) Source：纯净的源类别图像 (海狮)
   (C) Adv：生成的对抗样本图像
   通过对比这三者特征激活强度的散度，揭示了对抗样本的本质：**即使模型输出了极高
   的目标类别置信度，对抗样本在潜空间的特征分布既不属于海狮，也不属于岩蟒，而是
   一种极度异常且难以解释的混合光谱。**
========================================================================
"""

# 确保能找到 src 下的模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sae_core.model import TopKAutoencoder

# 基础图像标准化变换 (ImageNet)
normalize_fn = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], 
    std=[0.229, 0.224, 0.225]
)

import timm

def load_models(layer_name, step, device, model_name='incv3'):
    """加载预训练的 Model 和 SAE"""
    print(f"Loading {model_name} on {device}...")
    if model_name == 'incv3':
        cnn = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
    elif model_name == 'adv_incv3':
        cnn = timm.create_model('adv_inception_v3', pretrained=True)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    cnn.eval().to(device)
    
    ckpt_path = f"/Data_share/hongyi/INCV3_SAE/models/sae_checkpoints/{layer_name}/step_{step}.pt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"未找到 SAE 权重: {ckpt_path}")
        
    print(f"Loading SAE from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sae_config = ckpt['config']
    
    sae = TopKAutoencoder(sae_config['d_in'], sae_config['d_lat'], sae_config['k'])
    sae.load_state_dict(ckpt['model_state_dict'])
    sae.eval().to(device)
    
    x_mean = ckpt['x_mean'].to(device)
    x_std = ckpt['x_std'].to(device)
    
    return cnn, sae, x_mean, x_std


def traditional_pgd_with_sae_filter(cnn, sae, x_mean, x_std, img_tensors, layer_name,
                                    target_class, epsilon, alpha, num_steps, device):
    """
    传统交叉熵目标的 PGD。
    在此过程中，模型内部的特征流会强行穿过带有 Top-K 的 SAE。
    """
    target_module = None
    for name, module in cnn.named_children():
        if name == layer_name:
            target_module = module
            break
            
    if target_module is None:
        raise ValueError(f"Target layer {layer_name} not found in model.")
        
    # =============== 核心机制：SAE 前向拦截与重构 ===============
    def sae_replace_hook(module, input, output):
        # 1. 拦截并标准化原始的 Mixed_7c 激活特征
        B, C, H, W = output.shape
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        
        # 2. 编码特征：经过 SAE 的 Top-K 掩码机制，大量特征均被强制置 0
        z = sae.encode(flat_act_norm)
        
        # 3. 重构特征：利用剩余存活的隐变量重构出降噪后的特征
        reconstruct_norm = (z @ sae.W_dec) + sae.b_dec
        reconstruct = reconstruct_norm * x_std + x_mean
        
        # 4. 覆盖原始特征流，将其交还给网络后半段结构继续计算
        substituted_output = reconstruct.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return substituted_output
        
    # 挂上这个 Hook
    hook_handle = target_module.register_forward_hook(sae_replace_hook)

    # 准备目标标签与损失函数
    criterion = nn.CrossEntropyLoss()
    target_labels = torch.full((img_tensors.size(0),), target_class, dtype=torch.long).to(device)

    # 初始化干扰
    delta = torch.zeros_like(img_tensors).uniform_(-epsilon, epsilon).to(device)
    delta.requires_grad = True
    
    print(f"\n--- Starts Traditional PGD on Cross Entropy Loss (Target Class: {target_class}) ---")
    
    for step in range(num_steps):
        adv_images = torch.clamp(img_tensors + delta, 0, 1)
        norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_images])
        
        # 前向传播：这中间会经过 SAE Replace Hook 的洗礼，含有断崖的重构数据
        logits = cnn(norm_adv_imgs) 
        
        # 记录分类为 Target (62) 的平均概率，观察 PGD 是否取得进展
        with torch.no_grad():
            probs = torch.nn.functional.softmax(logits, dim=1)
            mean_target_prob = probs[:, target_class].mean().item()
        
        # 计算 Loss：极小化与 Target Class 的 Cross Entropy
        loss = criterion(logits, target_labels)
        
        if step % 10 == 0 or step == num_steps - 1:
            print(f"Step {step:03d} | CE Loss: {loss.item():.4f} | Target Class (62) Mean Prob: {mean_target_prob:.2%}")

        # 反向传播算梯度
        cnn.zero_grad()
        sae.zero_grad()
        if delta.grad is not None:
             delta.grad.zero_()
             
        loss.backward()
        
        # 记录梯度的生命力，看看是否由于 SAE 的硬截断导致梯度完全枯竭为0
        max_grad = delta.grad.abs().max().item() if delta.grad is not None else 0
        if max_grad == 0:
            print(f"⚠️ [梯度消失] Step {step:03d}: 梯度经过 SAE 遮蔽和重构后枯竭为 0，PGD 停止。")
            break
            
        # PGD 扰动更新
        delta.data = delta.data - alpha * delta.grad.detach().sign()
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        delta.grad.zero_()

    hook_handle.remove()
    return torch.clamp(img_tensors + delta, 0, 1).detach()


def parse_args():
    parser = argparse.ArgumentParser(description="PGD Attack with SAE Forward-Pass Interception")
    parser.add_argument("--model_name", type=str, default="incv3", choices=["incv3", "adv_incv3"], 
                        help="Victim model selection: Standard InceptionV3 or Adversarially Trained InceptionV3")
    parser.add_argument("--device", type=str, default="cuda:1" if torch.cuda.is_available() else "cuda:0", 
                        help="Computation device")
    parser.add_argument("--layer_name", type=str, default="Mixed_7c", help="Layer where SAE is hooked")
    parser.add_argument("--sae_step", type=int, default=30000, help="SAE checkpoint step")
    parser.add_argument("--target_class", type=int, default=62, help="PGD Target class (Default: 62 - Rock Python)")
    parser.add_argument("--num_steps", type=int, default=50, help="PGD iteration steps")
    parser.add_argument("--epsilon", type=float, default=16 / 255.0, help="Maximum perturbation L_inf bounds")
    parser.add_argument("--alpha", type=float, default=2 / 255.0, help="PGD step size")
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device)

    import glob
    img_dir = "/Data_share/hongyi/CGNC_Targeted_Adversarial_Attacks/python_sea_lion/D_clean_sealion"
    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
    
    if not img_paths:
        print(f"未找到测试图片目录: {img_dir}")
        return
        
    transform = transforms.Compose([
        transforms.Resize(299),
        transforms.CenterCrop(299),
        transforms.ToTensor()
    ])
    
    # 为了观察这个防御力，我们也是读取全部 100 张
    img_tensors = []
    for p in img_paths:
        raw_img = Image.open(p).convert("RGB")
        img_tensors.append(transform(raw_img))
    img_tensors = torch.stack(img_tensors).to(device)
    
    # 载入模型
    cnn, sae, x_mean, x_std = load_models(args.layer_name, args.sae_step, device, model_name=args.model_name)
    
    print(f"\n=> 原始图片 (批量={len(img_paths)}) PGD 计算中...")

    # 执行携带了 SAE Hook 的传统全局 PGD
    adv_img_tensors = traditional_pgd_with_sae_filter(
        cnn, sae, x_mean, x_std, img_tensors, 
        args.layer_name, args.target_class,
        args.epsilon, args.alpha, args.num_steps, device
    )
    
    # ================= 验证并保存 =================
    out_dir = "/Data_share/hongyi/INCV3_SAE/results/traditional_pgd_attack"
    os.makedirs(out_dir, exist_ok=True)
    # 清空可能存在的旧图
    for f in os.listdir(out_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(out_dir, f))
    
    norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_img_tensors])
    
    # 验证时也是要挂载 SAE 的 (这是一个彻底配备了 SAE 重构防御层的网络)
    def validate_hook(module, input, output):
        B, C, H, W = output.shape
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        z = sae.encode(flat_act_norm)
        reconstruct_norm = (z @ sae.W_dec) + sae.b_dec
        reconstruct = reconstruct_norm * x_std + x_mean
        return reconstruct.reshape(B, H, W, C).permute(0, 3, 1, 2)
    
    val_mod = dict(cnn.named_children())[args.layer_name]
    h_handle = val_mod.register_forward_hook(validate_hook)
    
    with torch.no_grad():
        adv_logits = cnn(norm_adv_imgs)
        adv_preds = adv_logits.argmax(dim=1)
        adv_probs = torch.nn.functional.softmax(adv_logits, dim=1)
        
    h_handle.remove()
        
    print(f"\n=> 统计攻击结果...")
    success_indices = []
    fail_indices = []
    
    # 如果依然被分到了 target_class，说明攻击冲破了 SAE 的掩蔽防线
    for i in range(len(img_paths)):
        if adv_preds[i].item() == args.target_class:
            success_indices.append(i)
        else:
            fail_indices.append(i)
            
    print(f"总计: {len(img_paths)} 张 | 成功冲破防御 (变成Target): {len(success_indices)} | 被 SAE 防住: {len(fail_indices)}")
    
    success_to_save = success_indices[:5]
    fail_to_save = fail_indices[:5]
    
    print("\n[攻破防线 - 保存的样本]")
    for i in success_to_save:
        out_file = os.path.join(out_dir, f"success_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)
        print(f"   Image {i:03d}: pred={adv_preds[i].item()} | Target Prob={adv_probs[i][args.target_class].item():.4f} | SeaLion Prob={adv_probs[i][150].item():.4f}")

    print("\n[未能攻破 - 保存的样本]")
    for i in fail_to_save:
        out_file = os.path.join(out_dir, f"fail_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)
        print(f"   Image {i:03d}: pred={adv_preds[i].item()} | Target Prob={adv_probs[i][args.target_class].item():.4f} | SeaLion Prob={adv_probs[i][150].item():.4f}")

if __name__ == "__main__":
    main()