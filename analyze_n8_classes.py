import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import models
from torchvision.models import Inception_V3_Weights
from PIL import Image
from tqdm import tqdm
import glob

# 引入模块
from src.sae_core.model import TopKAutoencoder
import config.extraction_config as cfg
from src.utils import ensure_dir
from src.analysis.n8_utils import TARGET_CLASSES, ORDERED_IDS, FeatureExtractor, get_transform

def analyze(args):
    device = torch.device(f"cuda:{args.gpu_id}")
    ensure_dir("results/figures")
    
    # --- 1. Load Models ---
    print(f"Analyzing SAE Features on {args.layer}...")
    
    # InceptionV3
    cnn = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
    cnn.eval().to(device)
    
    # SAE
    ckpt_path = f"models/sae_checkpoints/{args.layer}/step_{args.steps}.pt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    
    # FIX: 添加 weights_only=False 消除警告 (或者 True 如果你确信安全)
    # 这里为了兼容旧文件，先用 False，如果报错再改 True
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False) 
    
    cfg_sae = ckpt['config']
    sae = TopKAutoencoder(cfg_sae['d_in'], cfg_sae['d_lat'], cfg_sae['k'])
    sae.load_state_dict(ckpt['model_state_dict'])
    sae.eval().to(device)
    
    x_mean = ckpt['x_mean'].to(device)
    x_std = ckpt['x_std'].to(device)
    
    # Setup Hook
    extractor = FeatureExtractor(cnn, sae, args.layer, device)
    extractor.register()
    
    # --- 2. Data Sampling & Processing ---
    transform = get_transform()
    class_profiles = {}
    
    print("Sampling 100 images per class and computing features...")
    
    for cls_id in ORDERED_IDS:
        info = TARGET_CLASSES[cls_id]
        wnid = info['wnid']
        label = info['label']
        
        class_dir = os.path.join(cfg.TRAIN_DIR, wnid)
        image_files = glob.glob(os.path.join(class_dir, "*.JPEG"))
        
        if not image_files:
             # 有时候 ImageNet 扩展名是 .jpg
             image_files = glob.glob(os.path.join(class_dir, "*.jpg"))
        
        if len(image_files) < 100:
            print(f"Warning: Class {wnid} only has {len(image_files)} images.")
            selected_files = image_files
        else:
            selected_files = np.random.choice(image_files, 100, replace=False)
            
        # Batch Processing
        batch_tensor = []
        for img_path in selected_files:
            try:
                img = Image.open(img_path).convert('RGB')
                batch_tensor.append(transform(img))
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
        
        if not batch_tensor:
            continue
            
        batch_tensor = torch.stack(batch_tensor).to(device)
        
        # 分块处理以防显存溢出
        chunk_size = 25
        accumulated_vectors = []
        
        for i in range(0, len(batch_tensor), chunk_size):
            chunk = batch_tensor[i:i+chunk_size]
            
            # Get SAE Latents
            # extractor 内部已经加了 no_grad，且返回的是 detach 的 tensor
            z_spatial = extractor.get_sae_latents(chunk, x_mean, x_std)
            
            # Spatial Aggregation: Max Pooling
            # z_spatial: [B, H, W, d_lat] -> [B, d_lat]
            z_max, _ = torch.max(z_spatial.view(chunk.size(0), -1, cfg_sae['d_lat']), dim=1)
            
            accumulated_vectors.append(z_max.cpu()) # 移到 CPU
            
        # Class Aggregation: Mean over images
        all_vectors = torch.cat(accumulated_vectors, dim=0)
        class_avg_vector = torch.mean(all_vectors, dim=0)
        
        # FIX: 这里一定要 detach().numpy()，虽然上面已经 .cpu() 了，但安全第一
        class_profiles[cls_id] = class_avg_vector.detach().numpy()
        print(f"   Processed {label}")

    extractor.remove()
    
    # --- 3. Visualization ---
    plot_top_k_features(class_profiles, args.layer)
    plot_similarity_matrix(class_profiles, args.layer)
    
def plot_top_k_features(profiles, layer_name):
    print("Plotting Top-K Features...")
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for i, cls_id in enumerate(ORDERED_IDS):
        ax = axes[i]
        if cls_id not in profiles:
            continue
            
        vec = profiles[cls_id]
        label = TARGET_CLASSES[cls_id]['label']
        
        # Get Top 10 indices
        top_indices = np.argsort(vec)[::-1][:10]
        top_values = vec[top_indices]
        
        ax.bar(range(10), top_values, color='skyblue')
        ax.set_xticks(range(10))
        ax.set_xticklabels(top_indices, rotation=45, fontsize=8)
        ax.set_title(label)
        ax.set_ylabel("Activation")
        
    plt.tight_layout()
    save_path = f"results/figures/top_features_{layer_name}.png"
    plt.savefig(save_path)
    print(f"✅ Saved Top-K plot to {save_path}")

def plot_similarity_matrix(profiles, layer_name):
    print("Plotting Similarity Matrix...")
    matrix = np.zeros((8, 8))
    
    valid_ids = [uid for uid in ORDERED_IDS if uid in profiles]
    labels = [TARGET_CLASSES[uid]['label'] for uid in valid_ids]
    vectors = [profiles[uid] for uid in valid_ids]
    
    # Normalize vectors
    norms = [np.linalg.norm(v) + 1e-9 for v in vectors]
    vectors = [v / n for v, n in zip(vectors, norms)]
    
    for i in range(len(vectors)):
        for j in range(len(vectors)):
            matrix[i, j] = np.dot(vectors[i], vectors[j])
            
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, xticklabels=labels, yticklabels=labels, cmap="viridis", vmin=0, vmax=1)
    plt.title(f"Class Feature Similarity ({layer_name})")
    
    save_path = f"results/figures/similarity_{layer_name}.png"
    plt.savefig(save_path)
    print(f"Saved Similarity Heatmap to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=str, default="Mixed_6e")
    parser.add_argument("--gpu_id", type=int, default=1)
    parser.add_argument("--steps", type=int, default=30000)
    args = parser.parse_args()
    
    analyze(args)