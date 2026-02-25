#!/bin/bash

# 确保目录存在
mkdir -p logs

# 定义总步数 (4096 batch size * 30000 steps = 1.2亿样本训练，足够收敛)
STEPS=30000

# GPU 1: Mixed_5d (Small)
# d_in=288, d_lat=4608, k=16
tmux new-session -d -s sae_5d "python train_sae.py --layer Mixed_5d --d_in 288 --d_lat 4608 --k 16 --gpu_id 1 --steps $STEPS; bash"
echo "Started Mixed_5d on GPU 1"

# GPU 2: Mixed_6e (Medium - Core)
# d_in=768, d_lat=12288, k=32
tmux new-session -d -s sae_6e "python train_sae.py --layer Mixed_6e --d_in 768 --d_lat 12288 --k 32 --gpu_id 2 --steps $STEPS; bash"
echo "Started Mixed_6e on GPU 2"

# GPU 3: Mixed_7c (Large)
# d_in=2048, d_lat=32768, k=64
tmux new-session -d -s sae_7c "python train_sae.py --layer Mixed_7c --d_in 2048 --d_lat 32768 --k 64 --gpu_id 3 --steps $STEPS; bash"
echo "Started Mixed_7c on GPU 3"

echo "✅ All training sessions launched in tmux. Use 'tmux attach -t sae_6e' to view."