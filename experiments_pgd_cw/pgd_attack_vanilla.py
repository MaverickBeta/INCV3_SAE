import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
from PIL import Image

"""
========================================================================
实验日志 (Experiment Log): 
基境对比实验 - 纯净 InceptionV3 上的原生 PGD 攻击 (Vanilla InceptionV3 PGD)

【实验目的】
这是与 `pgd_attack_traditional_ce.py` 相对照的“控制组 (Control Group)”。
在此脚本中，我们完全移除了 SAE (没有挂载任何拦截和重构的 Hook)，直接对
标准的 InceptionV3 模型发起针对目标类别 (Target_Class = 62) 的 PGD 投毒。

【预期与对比价值】
在没有了 SAE 的“Top-K 断崖屏蔽”之后，普通的 PGD 应该展现出极高的攻击效率和成功率。
以此确立一个 Baseline 成功率（例如 100 张图中 95 张被成功转化为 Python）。
然后用这个数字，去与带有 SAE 防御层的结果做比对分析，量化评估 SAE 对抗性白盒
攻击时造成的 Gradient Masking 阻绝效应。
========================================================================
"""

# ============ 实验配置 ============
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cuda:0")
TARGET_CLASS = 62          # 目标攻击类别: Rock Python
NUM_STEPS = 50             # PGD 的迭代步数
EPSILON = 16 / 255.0       # 最大扰动 L_inf 范围
ALPHA = 2 / 255.0          # PGD 单步步长
# ==================================

# 基础图像标准化变换 (ImageNet)
normalize_fn = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], 
    std=[0.229, 0.224, 0.225]
)

def pgd_attack_vanilla(cnn, img_tensors, target_class, epsilon, alpha, num_steps, device):
    """
    最经典的无修饰 PGD 攻击代码。
    """
    criterion = nn.CrossEntropyLoss()
    target_labels = torch.full((img_tensors.size(0),), target_class, dtype=torch.long).to(device)

    # 初始化干扰
    delta = torch.zeros_like(img_tensors).uniform_(-epsilon, epsilon).to(device)
    delta.requires_grad = True
    
    print(f"\n--- Starts Vanilla PGD on Standard InceptionV3 (Target Class: {target_class}) ---")
    
    for step in range(num_steps):
        adv_images = torch.clamp(img_tensors + delta, 0, 1)
        norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_images])
        
        # 直接通过原生模型，无任何 Hook 拦截
        logits = cnn(norm_adv_imgs) 
        
        with torch.no_grad():
            probs = torch.nn.functional.softmax(logits, dim=1)
            mean_target_prob = probs[:, target_class].mean().item()
        
        # 计算 Loss
        loss = criterion(logits, target_labels)
        
        if step % 10 == 0 or step == num_steps - 1:
            print(f"Step {step:03d} | CE Loss: {loss.item():.4f} | Target Class (62) Mean Prob: {mean_target_prob:.2%}")

        # 反向传播算梯度
        cnn.zero_grad()
        if delta.grad is not None:
             delta.grad.zero_()
             
        loss.backward()
        
        # PGD 扰动更新
        delta.data = delta.data - alpha * delta.grad.detach().sign()
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        delta.grad.zero_()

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
    
    img_tensors = []
    for p in img_paths:
        raw_img = Image.open(p).convert("RGB")
        img_tensors.append(transform(raw_img))
    
    img_tensors = torch.stack(img_tensors).to(DEVICE)
    
    # 仅须加载原版 InceptionV3
    print(f"Loading Vanilla InceptionV3 on {DEVICE}...")
    cnn = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
    cnn.eval().to(DEVICE)
    
    print(f"\n=> 原始图片 (批量={len(img_paths)}) PGD 计算中...")

    # 执行原版 PGD 攻击
    adv_img_tensors = pgd_attack_vanilla(
        cnn, img_tensors, TARGET_CLASS,
        EPSILON, ALPHA, NUM_STEPS, DEVICE
    )
    
    # ================= 验证并保存 =================
    out_dir = "../results/vanilla_pgd_attack"
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(out_dir, f))
    
    norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_img_tensors])
    
    with torch.no_grad():
        adv_logits = cnn(norm_adv_imgs)
        adv_preds = adv_logits.argmax(dim=1)
        adv_probs = torch.nn.functional.softmax(adv_logits, dim=1)
        
    print(f"\n=> 统计攻击结果...")
    success_indices = []
    fail_indices = []
    
    for i in range(len(img_paths)):
        if adv_preds[i].item() == 62:
            success_indices.append(i)
        else:
            fail_indices.append(i)
            
    print(f"总计: {len(img_paths)} 张 | 成功改变分类 (变成Python): {len(success_indices)} | 攻击失败: {len(fail_indices)}")
    
    # ============== 保存对比样本 ==============
    # 在原生 PGD 下，通常成功率极高，我们保存前 5 张成功的图片以供对比噪声分布
    success_to_save = success_indices[:5]
    fail_to_save = fail_indices[:5]
    
    print("\n[攻击成功 - 保存的样本]")
    for i in success_to_save:
        out_file = os.path.join(out_dir, f"success_img_{i:03d}.png")
        transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)
        print(f"   Image {i:03d}: pred={adv_preds[i].item()} | Python Prob={adv_probs[i][62].item():.4f} | SeaLion Prob={adv_probs[i][150].item():.4f}")

    if fail_to_save:
        print("\n[攻击失败 - 保存的样本]")
        for i in fail_to_save:
            out_file = os.path.join(out_dir, f"fail_img_{i:03d}.png")
            transforms.ToPILImage()(adv_img_tensors[i].cpu()).save(out_file)
            print(f"   Image {i:03d}: pred={adv_preds[i].item()} | Python Prob={adv_probs[i][62].item():.4f} | SeaLion Prob={adv_probs[i][150].item():.4f}")

if __name__ == "__main__":
    main()