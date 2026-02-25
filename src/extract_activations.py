import os
import torch
import sys
from tqdm import tqdm
from einops import rearrange

# 添加项目根目录到 Path，防止 import 报错
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import config.extraction_config as cfg
from src.utils import set_seed, get_device, ensure_dir
from src.data.dataset import get_imagenet_loader
from src.model_utils.hooked_model import HookedInceptionV3

def main():
    # 1. 初始化
    set_seed(cfg.SEED)
    device = get_device()
    print(f"🚀 Starting extraction on {device}")
    
    # 准备保存目录
    buffers = {} # 内存缓冲区
    for layer_name, folder_name in cfg.TARGET_LAYERS.items():
        save_path = os.path.join(cfg.SAVE_DIR, folder_name)
        ensure_dir(save_path)
        buffers[layer_name] = []
        print(f"📂 Saving {layer_name} to {save_path}")

    # 2. 加载数据与模型
    loader = get_imagenet_loader(cfg.TRAIN_DIR, cfg.BATCH_SIZE, cfg.NUM_WORKERS)
    model = HookedInceptionV3(device=device, layer_names=list(cfg.TARGET_LAYERS.keys()))

    # 3. 开始循环
    total_images_processed = 0
    shard_count = 0
    
    progress_bar = tqdm(total=cfg.MAX_SAMPLES, desc="Extracting")
    
    for batch_idx, (images, _) in enumerate(loader):
        if total_images_processed >= cfg.MAX_SAMPLES:
            break
            
        # 前向传播，获取字典 {'Mixed_6e': Tensor, ...}
        activations_dict = model(images)
        
        current_batch_size = images.shape[0]
        total_images_processed += current_batch_size
        progress_bar.update(current_batch_size)

        # 4. 处理每个层的激活值
        for layer_name, acts in activations_dict.items():
            # acts shape: [B, C, H, W]
            # 我们需要把它展平为 [B*H*W, C] 以便训练 SAE
            # 使用 einops 极其方便
            flat_acts = rearrange(acts, 'b c h w -> (b h w) c')
            
            # 移回 CPU 并转为半精度 (FP16) 节省硬盘空间
            flat_acts = flat_acts.cpu().to(torch.float16)
            
            buffers[layer_name].append(flat_acts)

        # 5. 检查是否需要存盘 (Shard)
        # 这里逻辑是：每处理 cfg.SHARD_SIZE 张图片，就存一次盘
        if total_images_processed % cfg.SHARD_SIZE < cfg.BATCH_SIZE and total_images_processed > 0:
            save_buffers(buffers, shard_count)
            shard_count += 1
            # 清空 Buffer
            for k in buffers:
                buffers[k] = []

    # 循环结束，保存剩余数据
    if any(len(b) > 0 for b in buffers.values()):
        print("💾 Saving final shard...")
        save_buffers(buffers, shard_count)

    print("\n✅ Extraction Complete!")

def save_buffers(buffers, shard_id):
    """将内存中的 list of tensors 拼接并保存"""
    for layer_name, tensor_list in buffers.items():
        if not tensor_list:
            continue
            
        # 拼接: [N1, C] + [N2, C] -> [N_total, C]
        data = torch.cat(tensor_list, dim=0)
        
        folder_name = cfg.TARGET_LAYERS[layer_name]
        filename = os.path.join(cfg.SAVE_DIR, folder_name, f"shard_{shard_id:04d}.pt")
        
        torch.save(data, filename)
        # 可以在这里打印一下 debug 信息，看看存了多少数据
        # print(f"Saved {filename}: {data.shape}")

if __name__ == "__main__":
    main()