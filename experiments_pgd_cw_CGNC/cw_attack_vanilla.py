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
基境对比实验 - 纯净 InceptionV3 上的 C&W (Carlini & Wagner) 攻击

【实验目的】
C&W 攻击被公认为是最强大的白盒对抗攻击之一。它通过自定义的 Margin Loss 
而非 Cross Entropy 来直接优化 Logits 的差异，同时结合了 L2 范数惩罚项来寻找
“最小可行扰动”。

在本脚本中，我们在原生 InceptionV3 再次建立强大的优化攻击基线。
目标类别依旧设定为 TARGET_CLASS = 62 (岩蟒)。
通过此实验以评估模型对于强对抗优化器的敏感度。
========================================================================
"""

# ============ 实验配置 ============
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cuda:0")
TARGET_CLASS = 62          
NUM_STEPS = 500            # C&W 通常需要较多的优化步数
C_PARAM = 1.0              # 权衡重构误差和攻击成功率的常数 C
LEARNING_RATE = 0.01       # Adam 优化器学习率
KAPPA = 0                  # C&W 损失分类间隔 Margin
# ==================================

normalize_fn = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], 
    std=[0.229, 0.224, 0.225]
)

def cw_attack_vanilla(cnn, img_tensors, target_class, num_steps, c_param, lr, kappa, device):
    """
    针对 L2 Norm 的 Carlini & Wagner Targeted Attack。
    """
    cnn.eval()
    batch_size = img_tensors.size(0)
    
    # C&W 使用一个无界变量 w 来替换有界的 delta，通过 tanh() 将图像限制在 [0, 1] 范围内。
    # 这样可以绕过梯度截断的问题。
    def atanh(x):
        return 0.5 * torch.log((1 + x) / (1 - x))
    
    # 缩放原始图像到 -1 到 1 附近以便 atanh 转换
    img_tensors_scaled = img_tensors * 2 - 1
    # 避免无穷大
    img_tensors_scaled = torch.clamp(img_tensors_scaled, -0.99999, 0.99999)
    w = atanh(img_tensors_scaled).to(device)
    w.requires_grad = True
    
    optimizer = optim.Adam([w], lr=lr)
    
    print(f"\n--- Starts Vanilla C&W L2 Attack (Target: {target_class}) ---")
    
    # 用来记录寻找过程中的最优对抗样本
    best_loss = [float('inf')] * batch_size
    best_adv_images = img_tensors.clone()
    
    for step in range(num_steps):
        # 1. 还原到 [0, 1] 空间得到对抗样本
        adv_images = 0.5 * (torch.tanh(w) + 1)
        
        # 2. 计算距离损失 L2 Norm
        l2_loss = torch.sum((adv_images - img_tensors) ** 2, dim=(1, 2, 3))
        
        # 3. 前传模型计算 Logits
        norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_images])
        logits = cnn(norm_adv_imgs)
        
        # 4. 计算 C&W 的 F(x) 分类损失
        # 提取目标类的 logits
        target_logits = logits[:, target_class]
        
        # 提取非目标类中最大的 logits
        # 我们先拷贝一份，将目标类设为一个极小值，再取最大
        logits_copy = logits.clone()
        logits_copy[:, target_class] = -float('inf')
        max_other_logits, _ = torch.max(logits_copy, dim=1)
        
        # 目标是：让 target_logits 明显大于 max_other_logits
        # 即 max(max_other_logits - target_logits + kappa, 0)
        f_loss = torch.clamp(max_other_logits - target_logits + kappa, min=0.0)
        
        # 5. 总损失
        total_loss = l2_loss + c_param * f_loss
        loss = total_loss.mean()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % 50 == 0 or step == num_steps - 1:
            with torch.no_grad():
                preds = logits.argmax(dim=1)
                success_rate = (preds == target_class).float().mean()
                mean_l2 = l2_loss.mean().item()
            print(f"Step {step:03d} | Total Loss: {loss.item():.4f} | L2: {mean_l2:.4f} | Target Acc: {success_rate:.2%}")
            
        # 记录成功的且 L2 差异最小的扰动
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            for i in range(batch_size):
                # 攻击如果成功，并且损失更小
                if preds[i] == target_class and total_loss[i] < best_loss[i]:
                    best_loss[i] = total_loss[i].item()
                    best_adv_images[i] = adv_images[i].detach()
                    
    return best_adv_images

def main():
    import glob
    img_dir = "../data/python_sea_lion/D_clean_sealion"
    # 读取完整数据集 100 张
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
    
    print(f"Loading Vanilla InceptionV3 on {DEVICE}...")
    cnn = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
    cnn.eval().to(DEVICE)
    
    print(f"\n=> 原始图片 (批量={len(img_paths)}) C&W 计算中 (注意缓慢)...")

    adv_img_tensors = cw_attack_vanilla(
        cnn, img_tensors, TARGET_CLASS,
        NUM_STEPS, C_PARAM, LEARNING_RATE, KAPPA, DEVICE
    )
    
    out_dir = "../results/vanilla_cw_attack"
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(out_dir, f))
    
    norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_img_tensors])
    
    with torch.no_grad():
        adv_logits = cnn(norm_adv_imgs)
        adv_preds = adv_logits.argmax(dim=1)
        adv_probs = torch.nn.functional.softmax(adv_logits, dim=1)
        
    print(f"\n=> C&W 攻击统计结果...")
    success_indices = []
    fail_indices = []
    
    for i in range(len(img_paths)):
        if adv_preds[i].item() == 62:
            success_indices.append(i)
        else:
            fail_indices.append(i)
            
    print(f"总计: {len(img_paths)} 张 | C&W 成功: {len(success_indices)} | 失败: {len(fail_indices)}")
    
    # 保存结果
    success_to_save = success_indices[:5]
    for i in success_to_save:
        out_file = os.path.join(out_dir, f"cw_success_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)
        
    for i in fail_indices[:5]:
        out_file = os.path.join(out_dir, f"cw_fail_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)

if __name__ == "__main__":
    main()