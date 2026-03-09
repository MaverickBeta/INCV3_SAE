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
import itertools
from tqdm import tqdm
import random

# Ensure src module access
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sae_core.model import TopKAutoencoder

normalize_fn = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], 
    std=[0.229, 0.224, 0.225]
)

import timm

def load_models(layer_name, step, device, model_name='incv3'):
    if model_name == 'incv3':
        cnn = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
    elif model_name == 'adv_incv3':
        cnn = timm.create_model('adv_inception_v3', pretrained=True)
    cnn.eval().to(device)
    
    ckpt_path = f"/Data_share/hongyi/INCV3_SAE/models/sae_checkpoints/{layer_name}/step_{step}.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sae_config = ckpt['config']
    
    sae = TopKAutoencoder(sae_config['d_in'], sae_config['d_lat'], sae_config['k'])
    sae.load_state_dict(ckpt['model_state_dict'])
    sae.eval().to(device)
    
    x_mean = ckpt['x_mean'].to(device)
    x_std = ckpt['x_std'].to(device)
    return cnn, sae, x_mean, x_std

def get_adversarial_images(cnn, sae, x_mean, x_std, img_tensors, layer_name, target_class, epsilon, alpha, num_steps, device):
    target_module = dict(cnn.named_children())[layer_name]
    
    def sae_replace_hook(module, input, output):
        B, C, H, W = output.shape
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        z = sae.encode(flat_act_norm)
        reconstruct_norm = (z @ sae.W_dec) + sae.b_dec
        reconstruct = reconstruct_norm * x_std + x_mean
        return reconstruct.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
    hook_handle = target_module.register_forward_hook(sae_replace_hook)
    criterion = nn.CrossEntropyLoss()
    target_labels = torch.full((img_tensors.size(0),), target_class, dtype=torch.long).to(device)

    delta = torch.zeros_like(img_tensors).uniform_(-epsilon, epsilon).to(device)
    delta.requires_grad = True
    
    for step in range(num_steps):
        adv_images = torch.clamp(img_tensors + delta, 0, 1)
        norm_adv_imgs = torch.stack([normalize_fn(img) for img in adv_images])
        logits = cnn(norm_adv_imgs)
        
        loss = criterion(logits, target_labels)
        cnn.zero_grad()
        sae.zero_grad()
        if delta.grad is not None: delta.grad.zero_()
        loss.backward()
        if delta.grad is None or delta.grad.abs().max().item() == 0: break
            
        delta.data = delta.data - alpha * delta.grad.detach().sign()
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        delta.grad.zero_()

    hook_handle.remove()
    return torch.clamp(img_tensors + delta, 0, 1).detach()

def get_sae_latents_max_pool(cnn, sae, x_mean, x_std, img_tensors, layer_name, device, batch_size=20):
    cnn.eval()
    sae.eval()
    z_list = []
    target_module = dict(cnn.named_children())[layer_name]
    
    def grab_z_hook(module, input, output):
        B, C, H, W = output.shape
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        with torch.no_grad():
            z = sae.encode(flat_act_norm)
        z_reshaped = z.view(B, H * W, -1)
        z_img_max, _ = torch.max(z_reshaped, dim=1)
        z_list.append(z_img_max.cpu())
        return output
        
    handle = target_module.register_forward_hook(grab_z_hook)
    with torch.no_grad():
        for i in range(0, len(img_tensors), batch_size):
            batch = img_tensors[i:i+batch_size]
            cnn(torch.stack([normalize_fn(img) for img in batch]).to(device))
    handle.remove()
    return torch.cat(z_list, dim=0)

def evaluate_ablation_combinations(cnn, sae, x_mean, x_std, adv_tensors, layer_name, feature_combinations, device, batch_size=25):
    """
    Evaluates a list of combinations. A combination is a tuple of feature indices to ablate.
    """
    cnn.eval()
    sae.eval()
    target_module = dict(cnn.named_children())[layer_name]
    
    # We will compute results for one combination at a time to keep logic simple
    results = [] # list of (combination, rock_python_acc, sea_lion_acc)
    
    for combo in tqdm(feature_combinations, desc="Evaluating Combinations"):
        def ablate_hook(module, input, output):
            B, C, H, W = output.shape
            flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
            flat_act_norm = (flat_act - x_mean) / x_std
            z = sae.encode(flat_act_norm)
            
            # Ablate candidate features
            if len(combo) > 0:
                z[:, list(combo)] = 0.0
                
            reconstruct_norm = (z @ sae.W_dec) + sae.b_dec
            reconstruct = reconstruct_norm * x_std + x_mean
            return reconstruct.reshape(B, H, W, C).permute(0, 3, 1, 2)
            
        handle = target_module.register_forward_hook(ablate_hook)
        
        rp_count = 0
        sl_count = 0
        total = len(adv_tensors)
        
        with torch.no_grad():
            for i in range(0, total, batch_size):
                batch = adv_tensors[i:i+batch_size]
                logits = cnn(torch.stack([normalize_fn(img) for img in batch]).to(device))
                preds = logits.argmax(dim=1).cpu()
                rp_count += (preds == 62).sum().item()
                sl_count += (preds == 150).sum().item()
                
        handle.remove()
        results.append((combo, rp_count / total, sl_count / total))
        
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="incv3")
    parser.add_argument("--device", type=str, default="cuda:4")
    parser.add_argument("--layer_name", type=str, default="Mixed_7c")
    parser.add_argument("--sae_step", type=int, default=30000)
    parser.add_argument("--top_k_pool", type=int, default=20, help="Pool size of candidate features")
    parser.add_argument("--samples_per_x", type=int, default=30, help="Random combinations per x to estimate Pareto")
    args = parser.parse_args()
    device = torch.device(args.device)

    sealion_dir = "/Data_share/hongyi/imagenet/val/n02077923"
    python_dir = "/Data_share/hongyi/imagenet/val/n01748264"
    
    sealion_paths = sorted(glob.glob(os.path.join(sealion_dir, "*.JPEG")))
    python_paths = sorted(glob.glob(os.path.join(python_dir, "*.JPEG")))
    actual_num_images = len(sealion_paths)
    
    transform = transforms.Compose([
        transforms.Resize(299), transforms.CenterCrop(299), transforms.ToTensor()
    ])
    
    sealion_tensors = torch.stack([transform(Image.open(p).convert("RGB")) for p in sealion_paths]).to(device)
    python_tensors = torch.stack([transform(Image.open(p).convert("RGB")) for p in python_paths]).to(device)
    
    cnn, sae, x_mean, x_std = load_models(args.layer_name, args.sae_step, device, model_name=args.model_name)
    
    print("1. Running PGD...")
    adv_tensors = get_adversarial_images(cnn, sae, x_mean, x_std, sealion_tensors, args.layer_name, 62, 16/255.0, 2/255.0, 50, device)
    
    print("2. Extracting Latents & Calculating Means...")
    z_python  = get_sae_latents_max_pool(cnn, sae, x_mean, x_std, python_tensors, args.layer_name, device)
    z_sealion = get_sae_latents_max_pool(cnn, sae, x_mean, x_std, sealion_tensors, args.layer_name, device)
    z_adv     = get_sae_latents_max_pool(cnn, sae, x_mean, x_std, adv_tensors, args.layer_name, device)
    
    def compute_mean(z): return (z.sum(dim=0) / ((z > 0).float().sum(dim=0) + 1e-9)).numpy()
    mean_tgt = compute_mean(z_python)
    mean_src = compute_mean(z_sealion)
    mean_adv = compute_mean(z_adv)
    
    print("3. Filtering Adversarial specific features (Adversarial > Source AND Adversarial > Target)...")
    valid_mask = (mean_adv > mean_src) & (mean_adv > mean_tgt) & (mean_adv > 1.0)
    valid_idx = np.where(valid_mask)[0]
    
    divergence = mean_adv[valid_idx] - np.maximum(mean_src[valid_idx], mean_tgt[valid_idx])
    sorted_candidates = valid_idx[np.argsort(divergence)[::-1]][:args.top_k_pool]
    
    print(f"Top {len(sorted_candidates)} Candidate Features Selected:")
    print(list(sorted_candidates))
    
    print("4. Generating Combinations for Pareto Estimation...")
    combinations_to_eval = [tuple()] # Baseline 0 features ablated
    pool_list = list(sorted_candidates)
    
    import math
    def nCr(n, r):
        return math.factorial(n) // math.factorial(r) // math.factorial(n-r)
    
    for x in range(1, len(pool_list) + 1):
        # Always include the greedy top-x
        greedy_top = tuple(pool_list[:x])
        combinations_to_eval.append(greedy_top)
        
        total_possible = nCr(len(pool_list), x)
        
        if total_possible <= args.samples_per_x + 1:
            # Add all combinations if the space is small enough
            for cb in itertools.combinations(pool_list, x):
                combinations_to_eval.append(cb)
        else:
            # Randomly sample by choosing x elements repeatedly
            seen = {greedy_top}
            attempts = 0
            while len(seen) < args.samples_per_x + 1 and attempts < args.samples_per_x * 10:
                cb = tuple(sorted(random.sample(pool_list, x)))
                if cb not in seen:
                    seen.add(cb)
                    combinations_to_eval.append(cb)
                attempts += 1
                
    combinations_to_eval = list(set(combinations_to_eval))
    print(f"Total Unique Combinations to Evaluate: {len(combinations_to_eval)}")
    
    print("5. Evaluating Combinations...")
    results = evaluate_ablation_combinations(cnn, sae, x_mean, x_std, adv_tensors, args.layer_name, combinations_to_eval, device)
    
    print("6. Plotting Pareto Optimal Curve...")
    x_vals = []
    y_rp = []
    
    # Find Pareto optimal for each x
    from collections import defaultdict
    best_rp_per_x = defaultdict(lambda: (1.0, None)) # Min RP
    
    # Gather scatter plot data
    all_x = []
    all_rp = []
    
    for (combo, rp_acc, sl_acc) in results:
        x_size = len(combo)
        all_x.append(x_size)
        all_rp.append(rp_acc)
        
        if rp_acc < best_rp_per_x[x_size][0]:
            best_rp_per_x[x_size] = (rp_acc, combo)
            
    import json
    
    # Process Pareto curve
    sorted_x = sorted(best_rp_per_x.keys())
    pareto_x = []
    pareto_y = []
    pareto_labels = []
    
    for x in sorted_x:
        rp_acc, combo = best_rp_per_x[x]
        pareto_x.append(x)
        pareto_y.append(rp_acc)
        # Store for all pareto points instead of just [1, 5, 10, 15, 20]
        pareto_labels.append((x, rp_acc, list(int(f) for f in combo)))
            
    # Save the data to JSON for interactive visualization
    json_data = {
        "metadata": {
            "num_images": actual_num_images,
            "top_k_pool": args.top_k_pool,
            "samples_per_x": args.samples_per_x
        },
        "all_points": {"x": all_x, "y": all_rp},
        "pareto_points": {"x": pareto_x, "y": pareto_y},
        "pareto_details": [{"x": p[0], "y": p[1], "features": p[2]} for p in pareto_labels]
    }
    
    json_path = "/Data_share/hongyi/INCV3_SAE/experiments_pgd_cw_CGNC/cascade_ablation_data.json"
    with open(json_path, "w") as f:
        json.dump(json_data, f)
    print(f"Data saved to {json_path}")
    
    plt.figure(figsize=(12, 7))
    plt.scatter(all_x, all_rp, color='gray', alpha=0.3, label='Sampled Combinations')
    plt.plot(pareto_x, pareto_y, 'r-o', linewidth=2, label='Pareto Optimal (Max Defense)')
    
    # Annotations
    for (x, rp_acc, combo) in pareto_labels:
        lbl = f"x={x}\nFeats: {combo}"
        if len(lbl) > 50: lbl = lbl[:50] + "..."
        plt.annotate(lbl, (x, rp_acc), textcoords="offset points", xytext=(0,10), 
                     ha='center', fontsize=8, bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="b", lw=1, alpha=0.8))
                     
    plt.title(f"Combinatorial Feature Ablation: PGD Attack Success Rate vs Ablated Features\n"
              f"(imgs={actual_num_images}, pool={args.top_k_pool}, samples/x={args.samples_per_x})", fontsize=11)
    plt.xlabel("Number of Features Ablated")
    plt.ylabel("Attack Success Rate (Rock Python Classification %)")
    
    tick_step = 5 if len(pool_list) >= 30 else 2
    plt.xticks(range(0, len(pool_list) + 1, tick_step))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    save_path = "/Data_share/hongyi/INCV3_SAE/figures/cascade_ablation_pareto.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"Done! Plot saved to {save_path}")

if __name__ == "__main__":
    main()
