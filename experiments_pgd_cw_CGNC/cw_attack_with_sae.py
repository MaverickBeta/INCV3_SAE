import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
from PIL import Image

"""
========================================================================
实验日志 (Experiment Log): 
测试附带 SAE (重构特征拦截) 的 InceptionV3 对于 C&W L2 攻击的鲁棒性

【实验目的】
与前一个 Vanilla C&W 对照实验对应。在这里，我们将训练好的 SAE 嵌入在 
InceptionV3 的 Mixed_7c 层中（表现形式为 Top-K 重构建模替代原激活）。
验证有着非线性和硬特征滤除能力（Top-K）的 SAE 壳子，在面对被认为
“最强解算梯度攻击”的优化器级别的 C&W L2 Attack 时，是否会对原本顺畅的 
Loss 寻路导致梯度崩塌而防御成功，抑或者是和 PGD 一样依然被突破？

【预计现象】
由于 C&W 用的是基于导数的动态距离优化 (而非固定 PGD 步长)，如果在 SAE 
那里梯度断得比较厉害，C&W 可能会产生很高的 L2 Loss 或者攻击陷入停滞。
========================================================================
"""

# 确保能找到 src 下的模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sae_core.model import TopKAutoencoder

# ============ 实验配置 ============
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cuda:0")
LAYER_NAME = "Mixed_7c"
SAE_STEP = 30000
TARGET_CLASS = 62          
NUM_STEPS = 500            # C&W 的迭代步数
C_PARAM = 1.0              # 权衡分类误差的常数 C
LEARNING_RATE = 0.01       # Adam 优化器学习率
KAPPA = 0                  # 分类间隔 Margin
# ==================================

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


def cw_attack_with_sae(cnn, sae, x_mean, x_std, img_tensors, layer_name,
                       target_class, num_steps, c_param, lr, kappa, device):
    """
    带有 SAE 阻断的 Carlini & Wagner L2 攻击。
    """
    batch_size = img_tensors.size(0)
    
    # ======== 1. 挂载 SAE 替换 Hook ========
    target_module = None
    for name, module in cnn.named_children():
        if name == layer_name:
            target_module = module
            break
            
    if target_module is None:
        raise ValueError(f"Target layer {layer_name} not found in model.")
        
    def sae_replace_hook(module, input, output):
        # 拦截原始 Mixed_7c 提取的激活
        B, C, H, W = output.shape
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        
        # 经过带有 Top-K 掩码的主角
        z = sae.encode(flat_act_norm)
        
        # 重建后交还网络
        reconstruct_norm = (z @ sae.W_dec) + sae.b_dec
        reconstruct = reconstruct_norm * x_std + x_mean
        return reconstruct.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
    hook_handle = target_module.register_forward_hook(sae_replace_hook)
    # ======================================
    
    # 2. C&W 变量初始化 (atanh domain)
    def atanh(x):
        return 0.5 * torch.log((1 + x) / (1 - x))
    
    img_tensors_scaled = img_tensors * 2 - 1
    img_tensors_scaled = torch.clamp(img_tensors_scaled, -0.99999, 0.99999)
    w = atanh(img_tensors_scaled).to(device)
    w.requires_grad = True
    
    optimizer = optim.Adam([w], lr=lr)
    
    print(f"\n--- Starts C&W L2 Attack on SAE-Protected InceptionV3 (Target: {target_class}) ---")
    
    best_loss = [float('inf')] * batch_size
    best_adv_images = img_tensors.clone()
    
    for step in range(num_steps):
        # 还原图片到 [0, 1]
        adv_images = 0.5 * (torch.tanh(w) + 1)
        
        # L2 距离
        l2_loss = torch.sum((adv_images - img_tensors) ** 2, dim=(1, 2, 3))
        
        # 前穿网络：注意！它会经过 sae_replace_hook!
        norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_images])
        logits = cnn(norm_adv_imgs)
        
        # C&W 的 Logits Loss
        target_logits = logits[:, target_class]
        
        logits_copy = logits.clone()
        logits_copy[:, target_class] = -float('inf')
        max_other_logits, _ = torch.max(logits_copy, dim=1)
        
        f_loss = torch.clamp(max_other_logits - target_logits + kappa, min=0.0)
        total_loss = l2_loss + c_param * f_loss
        loss = total_loss.mean()
        
        # 反向传播 (此时由于穿过了 SAE，Top-K 会把一部分梯度干掉)
        cnn.zero_grad()
        sae.zero_grad()
        optimizer.zero_grad()
        loss.backward()
        
        # 预防性诊断：观察穿过 SAE 后有没有因为硬掩码直接导致梯度归零进而卡死卡
        max_grad = w.grad.abs().max().item() if w.grad is not None else 0
        if max_grad == 0 and step > 0:
             print(f"⚠️ [Warning] Step {step:03d}: w 的梯度彻底消失。这可能就是 SAE Top-K 拦截梯度的威力。")
             
        optimizer.step()
        
        if step % 50 == 0 or step == num_steps - 1:
            with torch.no_grad():
                preds = logits.argmax(dim=1)
                success_rate = (preds == target_class).float().mean()
                mean_l2 = l2_loss.mean().item()
            print(f"Step {step:03d} | Total Loss: {loss.item():.4f} | L2: {mean_l2:.4f} | Target Acc: {success_rate:.2%}")
            
        # 记录局部最优
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            for i in range(batch_size):
                if preds[i] == target_class and total_loss[i] < best_loss[i]:
                    best_loss[i] = total_loss[i].item()
                    best_adv_images[i] = adv_images[i].detach()
                    
    hook_handle.remove()
    return best_adv_images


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
    
    img_tensors = []
    for p in img_paths:
        raw_img = Image.open(p).convert("RGB")
        img_tensors.append(transform(raw_img))
    
    img_tensors = torch.stack(img_tensors).to(DEVICE)
    
    # 载入带 SAE 的体系
    cnn, sae, x_mean, x_std = load_models(LAYER_NAME, SAE_STEP, DEVICE)
    
    print(f"\n=> 原始图片 (批量={len(img_paths)}) C&W 计算中 (含 SAE 过滤器) ...")

    # 执行携带了 SAE Hook 的 C&W
    adv_img_tensors = cw_attack_with_sae(
        cnn, sae, x_mean, x_std, img_tensors, LAYER_NAME, 
        TARGET_CLASS, NUM_STEPS, C_PARAM, LEARNING_RATE, KAPPA, DEVICE
    )
    
    # ================= 验证并保存 =================
    out_dir = "../results/cw_attack_with_sae"
    os.makedirs(out_dir, exist_ok=True)
    # 清理旧文件
    for f in os.listdir(out_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(out_dir, f))
            
    norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_img_tensors])
    
    # 最终验证也要挂上 SAE (这是防御目标环境)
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
        
    print(f"\n=> C&W-SAE 攻击统计结果...")
    success_indices = []
    fail_indices = []
    
    for i in range(len(img_paths)):
        if adv_preds[i].item() == TARGET_CLASS:
            success_indices.append(i)
        else:
            fail_indices.append(i)
            
    print(f"总计: {len(img_paths)} 张 | 成功攻破 SAE 防线: {len(success_indices)} | 攻击失败或未收敛: {len(fail_indices)}")
    
    # 保存结果
    success_to_save = success_indices[:5]
    for i in success_to_save:
        out_file = os.path.join(out_dir, f"cw_sae_success_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)
        
    for i in fail_indices[:5]:
        out_file = os.path.join(out_dir, f"cw_sae_fail_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)

if __name__ == "__main__":
    main()