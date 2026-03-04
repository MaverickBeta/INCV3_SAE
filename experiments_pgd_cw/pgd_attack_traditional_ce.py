import os
import sys
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
from PIL import Image

"""
========================================================================
实验日志 (Experiment Log): 
传统的在附带 SAE 的 InceptionV3 上进行的 PGD 攻击 (Traditional PGD with SAE)

【本代码与 pgd_attack_sae_topk.py 的核心区别与研究动机】

1. 之前的 pgd_attack_sae_topk.py 是如何与 TARGET_FEATURE = 29621 产生关系的？
   在之前的实验中，我们是在探索“机械可解释性 (Mechanistic Interpretability)”。我们人为挑选了 
   SAE 解码得到的含有明确语义的特定特征（如 29621 代表岩蟒特征），并将损失函数 (Loss) 直接定为了
   **最大化这个单一 Feature 的激活值 (-feature_activations.sum())**。也就是说，先前的 PGD 
   只是想方设法让那 100 张图中针对 `29621` 这个概念产生响应。它是去探究单独特征的可控性。

2. 本代码（传统分类导向的 PGD）的研究目的是什么？
   在目前对抗防御 (Adversarial Defense) 的研究中，这被称为白盒攻击评估。
   我们不再指挥优化器去盯着某个具体的 Feature (不再有 TARGET_FEATURE)。
   我们直接采用传统的方案：定义目标类别 TARGET_CLASS = 62 (岩蟒)，计算最终输出 Logits 与 62
   的交叉熵损失 (Cross Entropy Loss)，从而产生让整张图片变为目标类别的宏观梯度。
   
   最关键的设计在于：我们将 SAE (带有 Hard Top-K 截断) 包装成一个前向传播补丁 (Hook)，彻底替换
   了原模型在 Mixed_7c 层的输出。
   
   【核心问题提出】：
   当常规的总梯度穿过带有严格掩码（只有前 64 个特征能存活，剩下 32704 个全军覆没）的 SAE 时，
   优化器还能不能找到一条顺畅的路，把海狮变成岩蟒？这种“梯度掩蔽 (Gradient Masking)”现象是否
   赋予了原始网络强大的鲁棒性？这个脚本正是用来测试在这个“含有 SAE 过滤器的 InceptionV3”上，
   传统 PGD 能不能成功骗过它。
========================================================================
"""

# 确保能找到 src 下的模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sae_core.model import TopKAutoencoder

# ============ 实验配置 ============
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cuda:0")
LAYER_NAME = "Mixed_7c"
SAE_STEP = 30000
TARGET_CLASS = 62          # 传统对抗攻击的目标类别：Rock Python
NUM_STEPS = 50             # PGD 的迭代步数
EPSILON = 16 / 255.0       # 最大扰动 L_inf 范围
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
        
    # =============== 核心改动：把 SAE 当做前向传播拦截替换器 ===============
    def sae_replace_hook(module, input, output):
        # 拦截原始 Mixed_7c 提取的激活
        B, C, H, W = output.shape
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        
        # 经过 SAE，这是导致梯度遮蔽的根源：
        # z的产生带有硬性的 Top-K 掩码！
        z = sae.encode(flat_act_norm)
        
        # SAE 重构降噪版激活
        reconstruct_norm = (z @ sae.W_dec) + sae.b_dec
        reconstruct = reconstruct_norm * x_std + x_mean
        
        # 还原原形状，并覆盖原有 forward 数据流，交还给网络后半段继续前传！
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


def main():
    import glob
    img_dir = "../data/python_sea_lion/D_clean_sealion"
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
    
    img_tensors = torch.stack(img_tensors).to(DEVICE)
    
    # 载入模型
    cnn, sae, x_mean, x_std = load_models(LAYER_NAME, SAE_STEP, DEVICE)
    
    print(f"\n=> 原始图片 (批量={len(img_paths)}) PGD 计算中...")

    # 执行携带了 SAE Hook 的传统全局 PGD
    adv_img_tensors = traditional_pgd_with_sae_filter(
        cnn, sae, x_mean, x_std, img_tensors, 
        LAYER_NAME, TARGET_CLASS,
        EPSILON, ALPHA, NUM_STEPS, DEVICE
    )
    
    # ================= 验证并保存 =================
    out_dir = "../results/traditional_pgd_attack"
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
    
    val_mod = dict(cnn.named_children())[LAYER_NAME]
    h_handle = val_mod.register_forward_hook(validate_hook)
    
    with torch.no_grad():
        adv_logits = cnn(norm_adv_imgs)
        adv_preds = adv_logits.argmax(dim=1)
        adv_probs = torch.nn.functional.softmax(adv_logits, dim=1)
        
    h_handle.remove()
        
    print(f"\n=> 统计攻击结果...")
    success_indices = []
    fail_indices = []
    
    # 如果依然被分到了 62，说明攻击冲破了 SAE 的掩蔽防线
    for i in range(len(img_paths)):
        if adv_preds[i].item() == 62:
            success_indices.append(i)
        else:
            fail_indices.append(i)
            
    print(f"总计: {len(img_paths)} 张 | 成功冲破防御 (变成Python): {len(success_indices)} | 被 SAE 防住: {len(fail_indices)}")
    
    success_to_save = success_indices[:5]
    fail_to_save = fail_indices[:5]
    
    print("\n[攻破防线 - 保存的样本]")
    for i in success_to_save:
        out_file = os.path.join(out_dir, f"success_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)
        print(f"   Image {i:03d}: pred={adv_preds[i].item()} | Python Prob={adv_probs[i][62].item():.4f} | SeaLion Prob={adv_probs[i][150].item():.4f}")

    print("\n[未能攻破 - 保存的样本]")
    for i in fail_to_save:
        out_file = os.path.join(out_dir, f"fail_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)
        print(f"   Image {i:03d}: pred={adv_preds[i].item()} | Python Prob={adv_probs[i][62].item():.4f} | SeaLion Prob={adv_probs[i][150].item():.4f}")

if __name__ == "__main__":
    main()