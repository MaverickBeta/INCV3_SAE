import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import Inception_V3_Weights
from tqdm import tqdm

from src.sae_core.model import TopKAutoencoder
import config.extraction_config as cfg

# === 核心手术刀：Hook Class ===
class SAEInterventionHook:
    def __init__(self, sae_model, x_mean, x_std, device):
        self.sae = sae_model
        self.x_mean = x_mean.to(device)
        self.x_std = x_std.to(device)
        self.device = device
        self.hook_handle = None

    def hook_fn(self, module, input, output):
        """
        拦截 output (Batch, C, H, W)，进行 SAE 重构，然后返回
        """
        # output shape: [B, C, H, W]
        original_shape = output.shape
        B, C, H, W = original_shape
        
        # 1. 展平以适配 SAE: [B*H*W, C]
        # permute to [B, H, W, C] then reshape
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        
        # 2. 归一化 (使用训练时的统计量)
        flat_act_norm = (flat_act - self.x_mean) / self.x_std
        
        # 3. SAE 重构
        # TopKAutoencoder 的 forward 返回: x_reconstruct, z, ...
        # 我们只需要 x_reconstruct
        with torch.no_grad():
            reconstructed_norm, _, _ = self.sae(flat_act_norm)
            
        # 4. 反归一化 (这一步不做准确率会崩)
        reconstructed = reconstructed_norm * self.x_std + self.x_mean
        
        # 5. 恢复形状 [B, C, H, W]
        reconstructed = reconstructed.view(B, H, W, C).permute(0, 3, 1, 2)
        
        return reconstructed

    def register(self, target_module):
        self.hook_handle = target_module.register_forward_hook(self.hook_fn)

    def remove(self):
        if self.hook_handle:
            self.hook_handle.remove()

# === 主测试流程 ===
def evaluate(args):
    device = torch.device(f"cuda:{args.gpu_id}")
    print(f"🚀 Starting Impact Evaluation for {args.layer} on {device}")
    
    # 1. 加载数据 (ImageNet Val)
    # 使用标准 Inception 预处理
    val_transform = transforms.Compose([
        transforms.Resize(299),
        transforms.CenterCrop(299),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # 指向 imagenet/val
    val_dir = os.path.join(cfg.IMAGENET_ROOT, 'val') 
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
    
    # 这是一个快速测试，不需要跑完 50000 张，跑前 2000-5000 张足够看趋势了
    # 我们用 Subset 或者简单的 break
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4)
    
    # 2. 加载 InceptionV3
    model = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
    model.eval()
    model.to(device)
    
    # 3. 加载 SAE
    checkpoint_path = f"models/sae_checkpoints/{args.layer}/step_{args.steps}.pt"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
    print(f"Loading SAE checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    sae_config = checkpoint['config']
    sae = TopKAutoencoder(sae_config['d_in'], sae_config['d_lat'], sae_config['k'])
    sae.load_state_dict(checkpoint['model_state_dict'])
    sae.eval()
    sae.to(device)
    
    # 获取统计量
    x_mean = checkpoint['x_mean']
    x_std = checkpoint['x_std']

    # 4. 找到目标层
    target_module = None
    for name, module in model.named_children():
        if name == args.layer:
            target_module = module
            break
            
    if target_module is None:
        raise ValueError(f"Layer {args.layer} not found in InceptionV3")

    # 5. 对比测试 Loop
    print("Running baseline (Clean) vs Intervention (Patched)...")
    
    clean_correct = 0
    patched_correct = 0
    total = 0
    max_samples = 2000 # 测 2000 张图足够了，约 32 个 batch
    
    hook = SAEInterventionHook(sae, x_mean, x_std, device)
    
    # 这里我们采用一种稍微慢但准确的方法：
    # 同一个 batch 跑两次：一次没 hook，一次有 hook
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(tqdm(val_loader, total=max_samples//64)):
            if total >= max_samples:
                break
                
            images, labels = images.to(device), labels.to(device)
            
            # --- Run 1: Clean ---
            # 确保没有 hook
            # (InceptionV3 eval 返回的是 logits)
            logits_clean = model(images)
            preds_clean = logits_clean.argmax(dim=1)
            clean_correct += (preds_clean == labels).sum().item()
            
            # --- Run 2: Patched ---
            # 挂载 Hook
            hook.register(target_module)
            logits_patched = model(images)
            hook.remove() # 卸载 Hook
            
            preds_patched = logits_patched.argmax(dim=1)
            patched_correct += (preds_patched == labels).sum().item()
            
            total += labels.size(0)

    # 6. 结果统计
    clean_acc = 100 * clean_correct / total
    patched_acc = 100 * patched_correct / total
    drop = clean_acc - patched_acc
    
    print("\n" + "="*40)
    print(f"📊 SAE Impact Report: {args.layer}")
    print(f"Samples Tested: {total}")
    print(f"TopK (k): {sae_config['k']}")
    print(f"Dead Neurons: {checkpoint.get('dead_neurons_global', 'N/A')}")
    print("-" * 40)
    print(f"✅ Original Accuracy: {clean_acc:.2f}%")
    print(f"🔧 Patched Accuracy:  {patched_acc:.2f}%")
    print(f"📉 Accuracy Drop:     {drop:.2f}%")
    print("="*40)
    
    # 简单判定
    if drop < 2.0:
        print("Verdict: 🟢 Excellent! (Negligible impact)")
    elif drop < 10.0:
        print("Verdict: 🟡 Acceptable. (Minor degradation)")
    else:
        print("Verdict: 🔴 Poor. (Significant damage to model semantics)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=str, default="Mixed_5d")
    parser.add_argument("--gpu_id", type=int, default=1)
    parser.add_argument("--steps", type=int, default=30000)
    args = parser.parse_args()
    
    evaluate(args)