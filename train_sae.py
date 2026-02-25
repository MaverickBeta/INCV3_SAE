import os
import argparse
import torch
import torch.optim as optim
import torch.nn.functional as F
import wandb
from tqdm import tqdm

from src.sae_core.model import TopKAutoencoder
from src.data.buffer_loader import InfiniteBufferLoader
from src.utils import set_seed, ensure_dir
import config.extraction_config as cfg

def train(args):
    set_seed(42)
    device = torch.device(f"cuda:{args.gpu_id}")
    
    # 路径配置
    layer_folder = cfg.TARGET_LAYERS[args.layer]
    data_path = os.path.join(cfg.SAVE_DIR, layer_folder)
    save_dir = os.path.join("models", "sae_checkpoints", args.layer)
    ensure_dir(save_dir)

    print(f"🚀 Training SAE (V2 with AuxLoss) on {args.layer} | GPU {args.gpu_id}")

    # WandB
    run_name = f"SAE_V2_{args.layer}_k{args.k}"
    wandb.init(project="incv3-sae-topk", name=run_name, config=args, mode="online")

    # Loader
    loader = InfiniteBufferLoader(
        data_path, 
        batch_size=4096, 
        buffer_size=500_000, 
        device='cpu' 
    )

    model = TopKAutoencoder(d_in=args.d_in, d_lat=args.d_lat, k=args.k).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, betas=(0.9, 0.999))
    # 余弦退火调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    # --- Dead Neuron 统计相关 ---
    # 我们维护一个“死神经元”掩码：如果一个神经元在过去 N 步里都没激活，它就是死的
    dead_neuron_window = 1000 # 统计窗口
    activation_counts = torch.zeros(args.d_lat, device=device) # 累计激活次数

    pbar = tqdm(range(args.steps), desc="Training")
    
    for step in pbar:
        x = next(loader).to(device)
        
        # 归一化 (Input Normalization)
        with torch.no_grad():
            x_mean = x.mean(dim=0, keepdim=True)
            x_std = x.std(dim=0, keepdim=True) + 1e-6
            x_norm = (x - x_mean) / x_std

        # Forward
        # 注意：这里返回了 post_relu_acts (所有神经元的激活值，包括没进 TopK 的)
        x_reconstruct, z, post_relu_acts = model(x_norm)
        
        # 1. Main Loss: MSE
        mse_loss = torch.nn.functional.mse_loss(x_reconstruct, x_norm)
        
        # 2. Auxiliary Loss (复活死神经元)
        # 计算残差: 模型没解释的部分
        residual = x_norm - x_reconstruct.detach() # detach防止梯度回传给 decoder
        
        # 统计死神经元 (过去 dead_neuron_window 步内激活次数极少的)
        did_fire = (z > 0).float().sum(dim=0) # [d_lat]
        activation_counts += did_fire
        
        # 每隔一段时间计算一次 dead mask (避免每步计算太慢)
        if step % 100 == 0:
             # 如果平均每步激活小于 0.001 次 (即1000步里少于1次)，视为 Dead
            #is_dead = activation_counts < (0.001 * 4096 * 100) # Threshold
            is_dead = activation_counts < 10
            activation_counts.zero_() # 重置计数
        elif step < 100:
            is_dead = torch.zeros(args.d_lat, dtype=torch.bool, device=device)

        aux_loss = 0.0
        if is_dead.sum() > 0:
            # 这里的逻辑是：
            # 让死神经元的 Encoder 权重去预测 Residual。
            # 如果它预测得好，它的 activation 就会变大，下次就能进 TopK 了。
            
            # 选出死神经元的 pre-activations (注意是用 post_relu_acts，包含了未进 TopK 的值)
            # 我们希望 maximize (dead_neuron * residual) -> 也就是 minimize (dead_neuron - residual)^2
            # 这里的实现：计算 residual 在 dead neurons 上的投影误差
            
            # 简化版 Aux Loss (Anthropic/Google 风格):
            # L_aux = Mean( (W_enc_dead @ residual - bias_dead)^2 ) ???
            # 不，最直接的方法是：试图让死神经元重建 residual
            
            # 使用 model 的 decoder (权重共享或对齐) 来估算：
            # 我们直接优化 Encoder，让死神经元的输出 逼近 Residual 的方向
            # Ghost Grads 思想:
            # dead_latents = post_relu_acts[:, is_dead]
            # aux_reconstruct = dead_latents @ model.W_dec[is_dead, :]
            # aux_loss = (aux_reconstruct - residual).pow(2).mean()
            
            # 为了计算效率，我们只对 Encoder 加一个简单的 alignment loss
            # 让死神经元的 W_enc 对齐 Residual
            # loss = - (residual @ W_enc_dead).mean()
            
            k_aux = args.k // 2 # Aux loss 选前 k/2 个死神经元来优化
            
            # 计算 Residual 在所有死神经元上的投影
            # [Batch, n_dead]
            dead_acts = x_norm @ model.W_enc[:, is_dead] + model.b_enc[is_dead]
            dead_acts = F.relu(dead_acts)
            
            # 计算 Aux Reconstruction: [Batch, n_dead] @ [n_dead, d_in] -> [Batch, d_in]
            # 这一步计算量有点大，我们只取 Top 1 的死神经元来优化？
            # 或者简单点：Aux Loss = MSE( Dead_Acts, Residual_Projection )
            
            # 🚀 最稳健的 Aux Loss 实现: 
            # 鼓励死神经元的激活值变大，当且仅当它能解释 Residual
            # 我们直接用死神经元去拟合 Residual
            dead_dec = model.W_dec[is_dead, :].detach() # 这里的 Decoder 不更新
            dead_enc_out = dead_acts # [Batch, Dead]
            
            # 尝试重建 Residual
            aux_recon = dead_enc_out @ dead_dec # [Batch, d_in]
            aux_loss = torch.nn.functional.mse_loss(aux_recon, residual)

        # Total Loss
        # aux_coeff 通常设小一点，比如 1/32
        # loss = mse_loss + (1.0 / 32.0) * aux_loss
        #loss = mse_loss + 1.0 * aux_loss
        loss = mse_loss + args.aux_coeff * aux_loss
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        
        model.set_decoder_norm_to_unit_norm()
        optimizer.step()
        scheduler.step()

        # Logging
        if step % 100 == 0:
            current_dead_fraction = is_dead.float().mean().item()
            wandb.log({
                "loss": loss.item(),
                "mse_loss": mse_loss.item(),
                "aux_loss": aux_loss.item() if isinstance(aux_loss, torch.Tensor) else 0,
                "lr": scheduler.get_last_lr()[0],
                "dead_neurons_global": current_dead_fraction # 真正的全局死神经元比例
            })
            pbar.set_postfix({
                "Loss": f"{loss.item():.4f}", 
                "Dead": f"{current_dead_fraction:.2%}"
            })

        # Save Checkpoint
        if (step + 1) % 5000 == 0 or (step + 1) == args.steps:
            path = os.path.join(save_dir, f"step_{step+1}.pt")
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': vars(args),
                'x_mean': x_mean,
                'x_std': x_std
            }, path)

    print("✅ Training Finished!")
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=str, required=True)
    parser.add_argument("--d_in", type=int, required=True)
    parser.add_argument("--d_lat", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--aux_coeff", type=float, default=1.0, help="Weight for auxiliary loss")
    args = parser.parse_args()
    
    train(args)