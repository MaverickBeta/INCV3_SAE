"""
[实验 1] 特征消融打断验证实验 (Causal Ablation Study on Adversarial Counterparts)

核心思路：
【被动防御/拆桥】基于 PGD 动态生成的对抗样本（这些样本能够成功骗过模型将海狮认作蟒蛇）。
在模型隐藏层，通过 SAE 强制拔除并清洗掉（Ablation归零）那些被对抗扰动异常激活的、代表"蟒蛇"的高维稀疏特征（如29621、7553）。
从而硬性验证：掐断这些特定的"神经元伪造回路"后，原本完美的 PGD 攻击是否随之破产并让模型恢复清醒（或者至少偏离目标类别）。
"""
import os
import sys
import glob
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
from PIL import Image
import numpy as np
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sae_core.model import TopKAutoencoder
import timm

normalize_fn = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], 
    std=[0.229, 0.224, 0.225]
)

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
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"SAE checkpoint not found: {ckpt_path}")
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
    """运用传统PGD攻击生成对抗样本（通过SAE重构链路进行攻击）"""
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
        
        # 释放显存，避免爆炸，不过这里用整个batch可能不需要频繁打印
        if step % 10 == 0 or step == num_steps - 1:
            print(f"  Step {step}, Loss: {loss.item():.4f}")
            
        max_grad = delta.grad.abs().max().item() if delta.grad is not None else 0
        if max_grad == 0:
            print(f"Gradient diminished at step {step}")
            break
            
        delta.data = delta.data - alpha * delta.grad.detach().sign()
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        delta.grad.zero_()

    hook_handle.remove()
    return torch.clamp(img_tensors + delta, 0, 1).detach()


def perform_experiment(target_features):
    device = torch.device('cuda:4' if torch.cuda.is_available() else 'cpu')
    layer_name = 'Mixed_7c'
    source_class = 150 # Sea Lion
    target_class = 62  # Rock Python
    
    # PGD Params
    epsilon = 16 / 255.0
    alpha = 2 / 255.0
    num_steps = 50

    val_dir = "/Data_share/hongyi/imagenet/val/n02077923" # Sea Lion synset
    clean_paths = sorted(glob.glob(os.path.join(val_dir, "*")))
    
    if len(clean_paths) == 0:
        print(f"No images found in {val_dir}. Exiting.")
        return

    print(f"Found {len(clean_paths)} clean Sea Lion (class {source_class}) images.")

    transform = transforms.Compose([
        transforms.Resize(299),
        transforms.CenterCrop(299),
        transforms.ToTensor()
    ])
    
    cnn, sae, x_mean, x_std = load_models(layer_name, 30000, device, model_name='incv3')
    
    # Load all clean tensors
    print("Loading clean images to GPU...")
    clean_tensors = torch.stack([transform(Image.open(p).convert("RGB")) for p in clean_paths]).to(device)
    
    # Generate Adversarial Tensors targeting "Rock Python"
    print("\n[Phase 1] Generating Adversarial Images targeting Rock Python (62)...")
    adv_tensors = get_adversarial_images(
        cnn, sae, x_mean, x_std, clean_tensors, layer_name, target_class, 
        epsilon, alpha, num_steps, device
    )
    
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
        
    def sae_ablate_hook(module, input, output):
        B, C, H, W = output.shape
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        z = sae.encode(flat_act_norm)
        
        # Ablate the specific features
        for feature in target_features:
            z[:, feature] = 0.0
        
        reconstruct_norm = (z @ sae.W_dec) + sae.b_dec
        reconstruct = reconstruct_norm * x_std + x_mean
        substituted_output = reconstruct.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return substituted_output

    def get_predictions(img_tensors, hook=None):
        handle = None
        if hook:
            handle = target_module.register_forward_hook(hook)
            
        preds = []
        with torch.no_grad():
            for i in range(0, len(img_tensors), 20):  # Process in batches to avoid OOM
                batch = img_tensors[i:i+20]
                norm_batch = torch.stack([normalize_fn(img) for img in batch])
                logits = cnn(norm_batch)
                batch_preds = logits.argmax(dim=1).cpu().numpy()
                preds.extend(batch_preds)
                
        if handle:
            handle.remove()
        return np.array(preds)

    print("\n[Phase 2] Running Evaluations...")
    # Evaluate Clean
    clean_preds = get_predictions(clean_tensors, hook=None)
    
    # Evaluate Adv (various settings)
    recon_preds = get_predictions(adv_tensors, hook=sae_replace_hook)
    if target_features:
        ablated_preds = get_predictions(adv_tensors, hook=sae_ablate_hook)
    
    print("\n=== Results ===")
    print(f"Source Class (Sea Lion): {source_class}")
    print(f"Target Class (Rock Python): {target_class}")
    
    def print_stats(name, preds, target_id):
        success_count = (preds == target_id).sum()
        unique, counts = np.unique(preds, return_counts=True)
        top5 = sorted(zip(unique, counts), key=lambda x: x[1], reverse=True)[:5]
        
        print(f"\n[{name}]")
        print(f"Predicts Class {target_id}: {success_count}/{len(preds)}")
        print("Top Predictions:")
        for cls, count in top5:
            print(f"  Class {cls}: {count} times")
            
    print_stats("Clean Images (Original CNN)", clean_preds, source_class)
    print_stats("Adversarial Images (CNN with SAE Reconstruction, No Ablation) [Attack Success Rate]", recon_preds, target_class)
    
    if target_features:
        print_stats(f"Adversarial Images (CNN with SAE Recon, Ablating Features {target_features})", ablated_preds, target_class)
    else:
        print("\n[Note] No features specified for ablation. Skipping ablation results.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="[实验1: 特征消融验证] PGD Adversarial Generation & Latent Feature Ablation Study")
    parser.add_argument('--features', type=int, nargs='*', default=[],
                        help='List of features to ablate (e.g., --features 29621 7553). Default: none')
    args = parser.parse_args()
    
    print(f"Starting pipeline: generate PGD & ablate features {args.features}")
    perform_experiment(args.features)
