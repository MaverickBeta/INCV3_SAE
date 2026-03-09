import os
import sys
import glob
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import argparse

# 确保能找到 src 下的模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sae_core.model import TopKAutoencoder

normalize_fn = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], 
    std=[0.229, 0.224, 0.225]
)

import timm

def load_models(layer_name, step, device, model_name='incv3'):
    print(f"Loading {model_name} on {device}...")
    if model_name == 'incv3':
        cnn = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
    elif model_name == 'adv_incv3':
        cnn = timm.create_model('adv_inception_v3', pretrained=True)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    cnn.eval().to(device)
    
    ckpt_path = f"/Data_share/hongyi/INCV3_SAE/models/sae_checkpoints/{layer_name}/step_{step}.pt"
    print(f"Loading SAE from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sae_config = ckpt['config']
    
    sae = TopKAutoencoder(sae_config['d_in'], sae_config['d_lat'], sae_config['k'])
    sae.load_state_dict(ckpt['model_state_dict'])
    sae.eval().to(device)
    
    x_mean = ckpt['x_mean'].to(device)
    x_std = ckpt['x_std'].to(device)
    
    return cnn, sae, x_mean, x_std

def get_adversarial_images(cnn, sae, x_mean, x_std, img_tensors, layer_name, target_class, epsilon, alpha, num_steps, device):
    """运用传统PGD攻击生成对抗样本"""
    target_module = dict(cnn.named_children())[layer_name]
    
    def sae_replace_hook(module, input, output):
        B, C, H, W = output.shape
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        z = sae.encode(flat_act_norm)
        reconstruct_norm = (z @ sae.W_dec) + sae.b_dec
        reconstruct = reconstruct_norm * x_std + x_mean
        substituted_output = reconstruct.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return substituted_output
        
    hook_handle = target_module.register_forward_hook(sae_replace_hook)
    criterion = nn.CrossEntropyLoss()
    target_labels = torch.full((img_tensors.size(0),), target_class, dtype=torch.long).to(device)

    delta = torch.zeros_like(img_tensors).uniform_(-epsilon, epsilon).to(device)
    delta.requires_grad = True
    
    print(f"\n--- Running PGD Attack for {num_steps} steps ---")
    for step in range(num_steps):
        adv_images = torch.clamp(img_tensors + delta, 0, 1)
        norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_images])
        logits = cnn(norm_adv_imgs)
        
        loss = criterion(logits, target_labels)
        cnn.zero_grad()
        sae.zero_grad()
        if delta.grad is not None:
             delta.grad.zero_()
             
        loss.backward()
        
        max_grad = delta.grad.abs().max().item() if delta.grad is not None else 0
        if max_grad == 0:
            print(f"Gradient diminished at step {step}")
            break
            
        delta.data = delta.data - alpha * delta.grad.detach().sign()
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        delta.grad.zero_()

    hook_handle.remove()
    return torch.clamp(img_tensors + delta, 0, 1).detach()


def get_sae_latents_max_pool(cnn, sae, x_mean, x_std, img_tensors, layer_name, device, batch_size=20):
    """
    同 notebook：对提取的 feature 使用 spatial aggregation (Max Pooling)
    最后返回形状为 [N_total, d_lat]
    """
    cnn.eval()
    sae.eval()
    z_list = []
    
    target_module = dict(cnn.named_children())[layer_name]
    
    def grab_z_hook(module, input, output):
        # [B, C, H, W]
        B, C, H, W = output.shape
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        with torch.no_grad():
            z = sae.encode(flat_act_norm) # [B*H*W, d_lat]
            
        # 根据 notebook 的 Spatial Max Pooling 求张图最强激活
        z_reshaped = z.view(B, H * W, -1)
        z_img_max, _ = torch.max(z_reshaped, dim=1)  # [B, d_lat]
        z_list.append(z_img_max.cpu())
        
        return output
        
    handle = target_module.register_forward_hook(grab_z_hook)
    
    with torch.no_grad():
        for i in range(0, len(img_tensors), batch_size):
            batch = img_tensors[i:i+batch_size]
            norm_batch = torch.stack([normalize_fn(img) for img in batch]).to(device)
            cnn(norm_batch)
            
    handle.remove()
    return torch.cat(z_list, dim=0) # [N, d_lat]


def notebook_style_plot(mean_src, mean_adv, mean_tgt, model_name,
                        src_label="Sea Lion", tgt_label="Rock Python", 
                        intensity_threshold=3.0, top_k_filter=40, save_path=None):
    print("\n🚀 Generating Adversarial Spectrum (Notebook Style)...")

    # 1. Feature Selection (Union Strategy)
    def get_top_indices(mean_vector, k, threshold):
        valid = np.where(mean_vector > threshold)[0]
        if len(valid) == 0: return np.array([], dtype=int)
        sorted_idx = valid[np.argsort(mean_vector[valid])[::-1]]
        return sorted_idx[:k]

    idx_src = get_top_indices(mean_src, k=top_k_filter, threshold=intensity_threshold)
    idx_tgt = get_top_indices(mean_tgt, k=top_k_filter, threshold=intensity_threshold)
    idx_adv = get_top_indices(mean_adv, k=top_k_filter, threshold=intensity_threshold)
    
    union_indices = np.unique(np.concatenate([idx_src, idx_tgt, idx_adv]))
    print(f"📊 Selected {len(union_indices)} unique features for the spectrum.")

    # 2. Sorting Metric: Divergence
    divergence = []
    for idx in union_indices:
        val_tgt = mean_tgt[idx] if mean_tgt[idx] > 1.0 else 0
        val_src = mean_src[idx] if mean_src[idx] > 1.0 else 0
        d = val_tgt - val_src
        divergence.append(d)
        
    sort_order = np.argsort(divergence)[::-1]
    sorted_indices = union_indices[sort_order]
    
    plot_src = [mean_src[i] for i in sorted_indices]
    plot_tgt = [mean_tgt[i] for i in sorted_indices]
    plot_adv = [mean_adv[i] for i in sorted_indices]
    
    # 3. Visualization
    fig, ax = plt.subplots(figsize=(20, 8))
    x = np.arange(len(sorted_indices))
    width = 0.25  
    
    ax.bar(x - width, plot_tgt, width, label=f'Clean {tgt_label} (Target)', color='tab:orange', alpha=0.7)
    ax.bar(x, plot_adv, width, label='Adversarial Image', color='tab:purple', alpha=0.8, edgecolor='black', linewidth=1)
    ax.bar(x + width, plot_src, width, label=f'Clean {src_label} (Source)', color='tab:blue', alpha=0.7)
    
    ax.set_ylabel('Mean Activation Intensity', fontsize=12)
    ax.set_xlabel('Latent Feature ID (Sorted by Divergence: Target -> Source)', fontsize=12)
    ax.set_title(f'Adversarial Spectrum ({model_name}): {src_label} -> {tgt_label}\n(Left: Target Features | Center: Shared | Right: Source Features)', fontsize=16)
    
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_indices, rotation=90, fontsize=8)
    
    ax.legend(fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.grid(axis='x', linestyle=':', alpha=0.1)

    ax.annotate(f'Pure {tgt_label}\nFeatures', xy=(0.02, 0.95), xycoords='axes fraction', 
                xytext=(0.12, 0.95), arrowprops=dict(arrowstyle="->", color='orange'), color='orange', fontweight='bold')
    
    ax.annotate(f'Pure {src_label}\nFeatures', xy=(0.98, 0.95), xycoords='axes fraction', 
                xytext=(0.88, 0.95), arrowprops=dict(arrowstyle="->", color='blue'), color='blue', fontweight='bold')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"🔥 Plot saved to {save_path}")
    else:
        plt.show()

def parse_args():
    parser = argparse.ArgumentParser(description="PGD SAE Feature Inspection")
    parser.add_argument("--model_name", type=str, default="incv3", choices=["incv3", "adv_incv3"], 
                        help="Victim model selection: Standard InceptionV3 or Adversarially Trained InceptionV3")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cuda:0", 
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

    sealion_dir = "/Data_share/hongyi/CGNC_Targeted_Adversarial_Attacks/python_sea_lion/D_clean_sealion"
    python_dir = "/Data_share/hongyi/CGNC_Targeted_Adversarial_Attacks/python_sea_lion/A_clean_python"
    
    sealion_paths = sorted(glob.glob(os.path.join(sealion_dir, "*.png")))
    python_paths = sorted(glob.glob(os.path.join(python_dir, "*.png")))
    
    # Check if paths exist
    if not sealion_paths or not python_paths:
        print("未找到图片目录，请检查路径。")
        return

    transform = transforms.Compose([
        transforms.Resize(299),
        transforms.CenterCrop(299),
        transforms.ToTensor()
    ])
    
    print("Loading datasets...")
    # Load identical amount directly into tensors
    sealion_tensors = torch.stack([transform(Image.open(p).convert("RGB")) for p in sealion_paths]).to(device)
    python_tensors = torch.stack([transform(Image.open(p).convert("RGB")) for p in python_paths[:len(sealion_paths)]]).to(device)
    
    cnn, sae, x_mean, x_std = load_models(args.layer_name, args.sae_step, device, model_name=args.model_name)
    
    # 1. PGD Attack -> 生成 Adv 组
    adv_tensors = get_adversarial_images(
        cnn, sae, x_mean, x_std, sealion_tensors, args.layer_name, args.target_class, 
        args.epsilon, args.alpha, args.num_steps, device
    )
    
    # 2. 提取特征，返回 [N, d_lat] (和notebook一致)
    print("\nExtracting SAE Latents (Max pooling over spatial dimensions)...")
    z_python  = get_sae_latents_max_pool(cnn, sae, x_mean, x_std, python_tensors, args.layer_name, device)
    z_sealion = get_sae_latents_max_pool(cnn, sae, x_mean, x_std, sealion_tensors, args.layer_name, device)
    z_adv     = get_sae_latents_max_pool(cnn, sae, x_mean, x_std, adv_tensors, args.layer_name, device)
    
    # 3. 计算 Mean Intensity (同 notebook 的计算方式：大于0才算入均值)
    def compute_mean(z):
        act_sum = z.sum(dim=0)
        act_count = (z > 0).float().sum(dim=0)
        return (act_sum / (act_count + 1e-9)).numpy()
        
    mean_tgt = compute_mean(z_python)
    mean_src = compute_mean(z_sealion)
    mean_adv = compute_mean(z_adv)
    
    # 4. 画图并保存
    save_path = f"/Data_share/hongyi/INCV3_SAE/figures/pgd_adv_spectrum_notebook_style_{args.model_name}.png"
    notebook_style_plot(
        mean_src=mean_src, 
        mean_adv=mean_adv, 
        mean_tgt=mean_tgt, 
        model_name=args.model_name,
        src_label="Sea Lion", 
        tgt_label="Rock Python", 
        intensity_threshold=5.0, # 同 notebook 设定
        top_k_filter=30,         # 同 notebook 设定
        save_path=save_path
    )

if __name__ == "__main__":
    main()
