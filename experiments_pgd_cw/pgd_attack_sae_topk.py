import os
import sys
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
from PIL import Image

# 确保能找到 src 下的模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sae_core.model import TopKAutoencoder

# ============ 实验配置 ============
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cuda:0")
LAYER_NAME = "Mixed_7c"
SAE_STEP = 30000
TARGET_FEATURE = 29621     # Rock Python 的核心 Feature
NUM_STEPS = 50             # PGD 的迭代步数
EPSILON = 16 / 255.0       # 最大扰动 L_inf 范围 (可适当放大看效果)
ALPHA = 2 / 255.0          # PGD 单步步长
# ==================================

# 基础图像标准化变换 (ImageNet)
normalize_fn = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], 
    std=[0.229, 0.224, 0.225]
)

def load_models(layer_name, step, device):
    """加载预训练的 InceptionV3 和 SAE"""
    print(f"Loading InceptionV3 on {device}...")
    cnn = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
    cnn.eval().to(device)
    
    ckpt_path = f"../models/sae_checkpoints/{layer_name}/step_{step}.pt"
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

def pgd_attack_topk(cnn, sae, x_mean, x_std, img_tensor, layer_name, feature_idx, 
                    epsilon, alpha, num_steps, device):
    """
    完全遵循您的方案：直接对 z = sae.encode(...) 的 Top-K 掩码输出求导
    旨在观察这种计算图下的表现（如是否存在 Dead Gradient）
    """
    # 1. 查找目标层并挂载 Hook 捕获特征输出
    target_module = None
    for name, module in cnn.named_children():
        if name == layer_name:
            target_module = module
            break
            
    if target_module is None:
        raise ValueError(f"Target layer {layer_name} not found in model.")
        
    captured_acts = {}
    def hook_fn(module, input, output):
        captured_acts['out'] = output
    hook_handle = target_module.register_forward_hook(hook_fn)
    
    # 2. 准备 PGD 变量
    delta = torch.zeros_like(img_tensor).uniform_(-epsilon, epsilon).to(device)
    delta.requires_grad = True
    original_imgs = img_tensor.to(device)
    
    print(f"\n--- Starts PGD (Top-K Exact Gradient) for Feature {feature_idx} ---")
    
    for step in range(num_steps):
        # 批量将扰动加在原始 [0, 1] 图片上
        adv_images = torch.clamp(original_imgs + delta, 0, 1)
        
        # Inception 需要经过 Normalize (批处理)
        norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_images])
        
        # 前向传播激活 Hook
        cnn(norm_adv_imgs)
        mixed_out = captured_acts['out']
        B, C, H, W = mixed_out.shape
        
        # 送给 SAE 之前，做必要的形状展平与标准化（使用 SAE 训练时的统计量）
        flat_act = mixed_out.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        
        # 直接调用 SAE 的编码器：这里内部会应用 Top-K
        # 梯度传播完全依赖于 PyTorch 中 Top-K 的实现（未进入 Top-K 则梯度为 0）
        z = sae.encode(flat_act_norm) 
        
        # 提取我们要攻击的那个 feature 在整个 spatial 维度 上的激活值
        feature_activations = z[:, feature_idx]
        
        # 目标是使得这个特征的激活值总和最大 (因此 loss 为负的激活和)
        loss = -feature_activations.sum()
        
        # 观察特征当前情况
        non_zero_ratio = (feature_activations > 0).float().mean().item()
        max_act = feature_activations.max().item()
        sum_act = feature_activations.sum().item()
        
        if step % 10 == 0 or step == num_steps - 1:
            print(f"Step {step:03d} | Loss: {loss.item():.4f} | Sum Activation: {sum_act:.4f} | Max Act: {max_act:.4f} | Active Ratio: {non_zero_ratio:.2%}")
        
        # 清零并反向传播
        cnn.zero_grad()
        sae.zero_grad()
        if delta.grad is not None:
             delta.grad.zero_()
             
        loss.backward()
        
        # == 这里是核心观察点 == 
        # 如果 Feature 根本没有在一个像素点进入 Top-K，delta.grad.max() 就会是 0
        if delta.grad is None or delta.grad.abs().max() == 0:
            print(f"⚠️ [中止] Step {step:03d}: 梯度由于 Top-K 掩码作用被完全阻断为 0！\n"
                  f"          因为 Feature {feature_idx} 在这步中根本没能进入前 K(64) 名，PGD 连方向都找不到了。")
            break
            
        # PGD 扰动更新
        delta.data = delta.data - alpha * delta.grad.detach().sign()
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        delta.grad.zero_()
        
    hook_handle.remove()
    final_adv_images = torch.clamp(original_imgs + delta, 0, 1).detach()
    return final_adv_images

def main():
    import glob
    img_dir = "../data/python_sea_lion/D_clean_sealion"
    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
    
    if not img_paths:
        print(f"未找到测试图片目录: {img_dir}")
        return
        
    # 读入与预处理图片为 [B, C, H, W] 的 Tensor
    transform = transforms.Compose([
        transforms.Resize(299),
        transforms.CenterCrop(299),
        transforms.ToTensor()
    ])
    
    img_tensors = []
    for p in img_paths:
        raw_img = Image.open(p).convert("RGB")
        img_tensors.append(transform(raw_img))
    
    img_tensors = torch.stack(img_tensors).to(DEVICE)
    
    # 载入模型
    cnn, sae, x_mean, x_std = load_models(LAYER_NAME, SAE_STEP, DEVICE)
    
    # 【测试前的原图预测】
    norm_imgs = torch.stack([normalize_fn(img) for img in img_tensors])
    with torch.no_grad():
        orig_logits = cnn(norm_imgs)
        orig_preds = orig_logits.argmax(dim=1)
        orig_probs = torch.nn.functional.softmax(orig_logits, dim=1)
        
    print(f"\n=> 原始图片 (批量={len(img_paths)}) PGD 计算中...")

    # 执行基于您方案（Top-K Exact Gradient）的批量 PGD 攻击
    adv_img_tensors = pgd_attack_topk(
        cnn, sae, x_mean, x_std, img_tensors, 
        LAYER_NAME, TARGET_FEATURE,
        EPSILON, ALPHA, NUM_STEPS, DEVICE
    )
    
    # 保存结果图片并计算最终预测
    out_dir = "../results/pgd_attack"
    os.makedirs(out_dir, exist_ok=True)
    
    # 分批次或一次性前传看显存，这里 100 张一般 GPU 也扛得住
    norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_img_tensors])
    with torch.no_grad():
        adv_logits = cnn(norm_adv_imgs)
        adv_preds = adv_logits.argmax(dim=1)
        adv_probs = torch.nn.functional.softmax(adv_logits, dim=1)
        
    print(f"\n=> 统计攻击结果...")
    success_indices = []
    fail_indices = []
    
    # 目标是将其扰动为 Python (Class 62), 原本是 Sea Lion(150), 如果分类成了 62 就是成功
    for i in range(len(img_paths)):
        if adv_preds[i].item() == 62:
            success_indices.append(i)
        else:
            fail_indices.append(i)
            
    print(f"总计: {len(img_paths)} 张 | 成功 (变成Python): {len(success_indices)} | 失败: {len(fail_indices)}")
    
    # 分别最多存 5 张成功和 5 张失败的
    success_to_save = success_indices[:5]
    fail_to_save = fail_indices[:5]
    
    print("\n[保存的成功样本]")
    for i in success_to_save:
        out_file = os.path.join(out_dir, f"success_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)
        print(f"   Image {i:03d}: pred={adv_preds[i].item()} | Python Prob={adv_probs[i][62].item():.4f} | SeaLion Prob={adv_probs[i][150].item():.4f}")

    print("\n[保存的失败样本]")
    for i in fail_to_save:
        out_file = os.path.join(out_dir, f"fail_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)
        print(f"   Image {i:03d}: pred={adv_preds[i].item()} | Python Prob={adv_probs[i][62].item():.4f} | SeaLion Prob={adv_probs[i][150].item():.4f}")

if __name__ == "__main__":
    main()
