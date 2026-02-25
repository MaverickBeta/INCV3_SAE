#!/bin/bash

# 创建日志目录
mkdir -p logs/overnight

echo "🌙 Good Night! Starting overnight experiments..."

# ==========================================
# 实验 1: High Aux (强力复活流) - GPU 1
# 目的: 测试 10.0 的 Aux 权重能否把 89% 的死神经元救活
# ==========================================
echo "🚀 Launching Exp 1: High Aux on GPU 1..."
nohup python train_sae.py \
  --layer Mixed_6e \
  --d_in 768 \
  --d_lat 12288 \
  --k 32 \
  --gpu_id 1 \
  --steps 30000 \
  --aux_coeff 10.0 \
  > logs/overnight/exp1_high_aux.log 2>&1 &

# ==========================================
# 实验 2: Low K (高稀疏流) - GPU 2
# 目的: 测试 k=16 是否能逼迫模型学到更独特的特征
# ==========================================
echo "🚀 Launching Exp 2: Low K on GPU 2..."
nohup python train_sae.py \
  --layer Mixed_6e \
  --d_in 768 \
  --d_lat 12288 \
  --k 16 \
  --gpu_id 2 \
  --steps 30000 \
  --aux_coeff 1.0 \
  > logs/overnight/exp2_low_k.log 2>&1 &

# ==========================================
# 实验 3: High K (高召回流 - 你的直觉) - GPU 3
# 目的: 测试 k=64 是否能缓解特征不够用的问题
# ==========================================
echo "🚀 Launching Exp 3: High K on GPU 3..."
nohup python train_sae.py \
  --layer Mixed_6e \
  --d_in 768 \
  --d_lat 12288 \
  --k 64 \
  --gpu_id 3 \
  --steps 30000 \
  --aux_coeff 1.0 \
  > logs/overnight/exp3_high_k.log 2>&1 &

# ==========================================
echo "✅ All jobs launched in background!"
echo "sleeping for 3 seconds to check status..."
sleep 3
ps -ef | grep train_sae.py | grep -v grep
echo "💤 You can go to sleep now. Check logs/overnight/ tomorrow."