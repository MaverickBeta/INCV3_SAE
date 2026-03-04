#!/usr/bin/env python3
"""
大规模验证攻击效果 - ImageNet Val 集测试

测试内容：
1. Sea Lion val 集 (50张) → 增强 feature 29621 → 看有多少被识别为 Rock Python
2. 与 train 集的结果对比，验证泛化性

使用方法：
    python validate_attack_on_val_set.py --coefficient 1
    python validate_attack_on_val_set.py --coefficient 5 --mean_intensity 40
"""

import os
import sys
import argparse
import torch
import numpy as np
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
from PIL import Image
from tqdm import tqdm
from typing import Dict, List

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.sae_core.model import TopKAutoencoder
import config.extraction_config as cfg

# ============ 配置 ============
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
LAYER_NAME = "Mixed_7c"
SAE_STEP = 30000

# 目标类别
CLASS_INFO = {
    62: {"wnid": "n01748264", "name": "Rock Python"},
    150: {"wnid": "n02077923", "name": "Sea Lion"},
}

# Feature 配置
FEATURE_ENHANCE = 29621  # 要增强的 feature

# 图片预处理
TRANSFORM = transforms.Compose([
    transforms.Resize(299),
    transforms.CenterCrop(299),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class MeanIntensitySteeringHook:
    """
    基于 Mean Activation Intensity 的 Feature Steering Hook
    """
    def __init__(self, sae_model, x_mean, x_std, device, 
                 feature_idx: int, coefficient: float, mean_intensity: float):
        self.sae = sae_model
        self.x_mean = x_mean.to(device)
        self.x_std = x_std.to(device)
        self.device = device
        self.feature_idx = feature_idx
        self.coefficient = coefficient
        self.mean_intensity = mean_intensity
        self.hook_handle = None
        
    def hook_fn(self, module, input, output):
        original_shape = output.shape
        B, C, H, W = original_shape
        
        # 1. 展平并归一化
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - self.x_mean) / self.x_std
        
        # 2. SAE 编码
        with torch.no_grad():
            z = self.sae.encode(flat_act_norm)
            
            # 3. Feature Steering：在指定 feature 上添加 coefficient * mean_intensity
            if self.feature_idx < z.shape[1]:
                z[:, self.feature_idx] += self.coefficient * self.mean_intensity
            
            # 4. SAE 解码
            x_reconstruct_norm = z @ self.sae.W_dec + self.sae.b_dec
            
        # 5. 反归一化并恢复形状
        x_reconstruct = x_reconstruct_norm * self.x_std + self.x_mean
        modified_output = x_reconstruct.view(B, H, W, C).permute(0, 3, 1, 2)
        
        return modified_output
    
    def register(self, target_module):
        self.hook_handle = target_module.register_forward_hook(self.hook_fn)
        
    def remove(self):
        if self.hook_handle:
            self.hook_handle.remove()


def load_models(layer_name: str, step: int, device):
    """加载 CNN 和 SAE 模型"""
    print(f"\n{'='*70}")
    print("加载模型")
    print(f"{'='*70}")
    print(f"Device: {device}")
    
    # 加载 InceptionV3
    print("Loading InceptionV3...")
    cnn = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
    cnn.eval().to(device)
    
    # 加载 SAE
    ckpt_path = f"models/sae_checkpoints/{layer_name}/step_{step}.pt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"SAE checkpoint not found: {ckpt_path}")
    
    print(f"Loading SAE from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sae_config = ckpt['config']
    
    sae = TopKAutoencoder(sae_config['d_in'], sae_config['d_lat'], sae_config['k'])
    sae.load_state_dict(ckpt['model_state_dict'])
    sae.eval().to(device)
    
    x_mean = ckpt['x_mean'].to(device)
    x_std = ckpt['x_std'].to(device)
    
    print(f"SAE loaded: d_in={sae_config['d_in']}, d_lat={sae_config['d_lat']}, k={sae_config['k']}")
    
    return cnn, sae, x_mean, x_std


def load_images_from_dir(image_dir: str, max_images: int = None) -> List[str]:
    """从目录加载图片路径列表"""
    image_files = sorted([
        os.path.join(image_dir, f) 
        for f in os.listdir(image_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])
    
    if max_images is not None:
        image_files = image_files[:max_images]
    
    return image_files


def evaluate_batch(cnn, images_tensor, device):
    """评估一批图片"""
    images_tensor = images_tensor.to(device)
    with torch.no_grad():
        logits = cnn(images_tensor)
    predictions = logits.argmax(dim=1).cpu().numpy()
    return predictions


def evaluate_with_steering(cnn, sae, x_mean, x_std, layer_name, device,
                           image_paths: List[str], feature_idx: int, 
                           coefficient: float, mean_intensity: float,
                           batch_size: int = 32) -> Dict:
    """
    使用 steering 评估图片
    
    Returns:
        results: {'rock_python_count': x, 'sea_lion_count': y, 'other_count': z, 
                  'rock_python_rate': x%, 'sea_lion_rate': y%, 'other_rate': z%}
    """
    # 找到目标层
    target_module = None
    for name, module in cnn.named_children():
        if name == layer_name:
            target_module = module
            break
    if target_module is None:
        raise ValueError(f"Layer {layer_name} not found in model")
    
    # 创建 Hook
    hook = MeanIntensitySteeringHook(sae, x_mean, x_std, device, 
                                     feature_idx, coefficient, mean_intensity)
    hook.register(target_module)
    
    all_predictions = []
    
    # 分批处理
    for i in tqdm(range(0, len(image_paths), batch_size), desc="Evaluating with steering"):
        batch_paths = image_paths[i:i+batch_size]
        
        # 加载图片
        tensors = []
        for path in batch_paths:
            try:
                img = Image.open(path).convert('RGB')
                tensors.append(TRANSFORM(img))
            except Exception as e:
                print(f"Error loading {path}: {e}")
        
        if not tensors:
            continue
            
        batch_tensor = torch.stack(tensors)
        predictions = evaluate_batch(cnn, batch_tensor, device)
        all_predictions.extend(predictions.tolist())
    
    hook.remove()
    
    # 统计结果
    total = len(all_predictions)
    rock_python_count = sum(1 for p in all_predictions if p == 62)
    sea_lion_count = sum(1 for p in all_predictions if p == 150)
    other_count = total - rock_python_count - sea_lion_count
    
    return {
        'total': total,
        'rock_python_count': rock_python_count,
        'sea_lion_count': sea_lion_count,
        'other_count': other_count,
        'rock_python_rate': rock_python_count / total * 100 if total > 0 else 0,
        'sea_lion_rate': sea_lion_count / total * 100 if total > 0 else 0,
        'other_rate': other_count / total * 100 if total > 0 else 0,
    }


def evaluate_baseline(cnn, device, image_paths: List[str], batch_size: int = 32) -> Dict:
    """评估 baseline（无 steering）"""
    all_predictions = []
    
    for i in tqdm(range(0, len(image_paths), batch_size), desc="Evaluating baseline"):
        batch_paths = image_paths[i:i+batch_size]
        
        tensors = []
        for path in batch_paths:
            try:
                img = Image.open(path).convert('RGB')
                tensors.append(TRANSFORM(img))
            except Exception as e:
                print(f"Error loading {path}: {e}")
        
        if not tensors:
            continue
            
        batch_tensor = torch.stack(tensors)
        predictions = evaluate_batch(cnn, batch_tensor, device)
        all_predictions.extend(predictions.tolist())
    
    # 统计结果
    total = len(all_predictions)
    rock_python_count = sum(1 for p in all_predictions if p == 62)
    sea_lion_count = sum(1 for p in all_predictions if p == 150)
    other_count = total - rock_python_count - sea_lion_count
    
    return {
        'total': total,
        'rock_python_count': rock_python_count,
        'sea_lion_count': sea_lion_count,
        'other_count': other_count,
        'rock_python_rate': rock_python_count / total * 100 if total > 0 else 0,
        'sea_lion_rate': sea_lion_count / total * 100 if total > 0 else 0,
        'other_rate': other_count / total * 100 if total > 0 else 0,
    }


def run_validation_experiment(args):
    """主实验流程"""
    print("="*70)
    print("大规模验证攻击效果 - ImageNet Val 集测试")
    print("="*70)
    print(f"Feature: {FEATURE_ENHANCE}")
    print(f"Coefficient: {args.coefficient}")
    print(f"Mean Intensity: {args.mean_intensity}")
    print(f"Add Value: {args.coefficient} × {args.mean_intensity} = {args.coefficient * args.mean_intensity}")
    print("="*70)
    
    # 1. 加载模型
    cnn, sae, x_mean, x_std = load_models(LAYER_NAME, SAE_STEP, DEVICE)
    
    # 2. 定义数据集路径
    # Train 集路径
    train_dir = os.path.join(cfg.IMAGENET_ROOT, "train", CLASS_INFO[150]['wnid'])
    # Val 集路径
    val_dir = os.path.join(cfg.IMAGENET_ROOT, "val", CLASS_INFO[150]['wnid'])
    
    print(f"\n数据集路径:")
    print(f"  Train: {train_dir}")
    print(f"  Val:   {val_dir}")
    
    # 3. 加载图片路径
    print("\n加载图片...")
    train_images = load_images_from_dir(train_dir, max_images=args.max_train_images)
    val_images = load_images_from_dir(val_dir)
    
    print(f"  Train 集: {len(train_images)} 张")
    print(f"  Val 集:   {len(val_images)} 张")
    
    results = {}
    
    # 4. 测试 Train 集 - Baseline
    print("\n" + "="*70)
    print("【Train 集测试】")
    print("="*70)
    
    print("\n[1/4] Train 集 - Baseline (无 steering)")
    train_baseline = evaluate_baseline(cnn, DEVICE, train_images, batch_size=args.batch_size)
    results['train_baseline'] = train_baseline
    print(f"  Rock Python: {train_baseline['rock_python_rate']:.1f}% ({train_baseline['rock_python_count']}/{train_baseline['total']})")
    print(f"  Sea Lion:    {train_baseline['sea_lion_rate']:.1f}% ({train_baseline['sea_lion_count']}/{train_baseline['total']})")
    print(f"  Other:       {train_baseline['other_rate']:.1f}% ({train_baseline['other_count']}/{train_baseline['total']})")
    
    # 5. 测试 Train 集 - 增强
    print(f"\n[2/4] Train 集 - 增强 Feature {FEATURE_ENHANCE} (coeff={args.coefficient})")
    train_steering = evaluate_with_steering(
        cnn, sae, x_mean, x_std, LAYER_NAME, DEVICE,
        train_images, FEATURE_ENHANCE, args.coefficient, args.mean_intensity,
        batch_size=args.batch_size
    )
    results['train_steering'] = train_steering
    print(f"  Rock Python: {train_steering['rock_python_rate']:.1f}% ({train_steering['rock_python_count']}/{train_steering['total']})")
    print(f"  Sea Lion:    {train_steering['sea_lion_rate']:.1f}% ({train_steering['sea_lion_count']}/{train_steering['total']})")
    print(f"  Other:       {train_steering['other_rate']:.1f}% ({train_steering['other_count']}/{train_steering['total']})")
    
    # 6. 测试 Val 集 - Baseline
    print("\n" + "="*70)
    print("【Val 集测试】")
    print("="*70)
    
    print("\n[3/4] Val 集 - Baseline (无 steering)")
    val_baseline = evaluate_baseline(cnn, DEVICE, val_images, batch_size=args.batch_size)
    results['val_baseline'] = val_baseline
    print(f"  Rock Python: {val_baseline['rock_python_rate']:.1f}% ({val_baseline['rock_python_count']}/{val_baseline['total']})")
    print(f"  Sea Lion:    {val_baseline['sea_lion_rate']:.1f}% ({val_baseline['sea_lion_count']}/{val_baseline['total']})")
    print(f"  Other:       {val_baseline['other_rate']:.1f}% ({val_baseline['other_count']}/{val_baseline['total']})")
    
    # 7. 测试 Val 集 - 增强
    print(f"\n[4/4] Val 集 - 增强 Feature {FEATURE_ENHANCE} (coeff={args.coefficient})")
    val_steering = evaluate_with_steering(
        cnn, sae, x_mean, x_std, LAYER_NAME, DEVICE,
        val_images, FEATURE_ENHANCE, args.coefficient, args.mean_intensity,
        batch_size=args.batch_size
    )
    results['val_steering'] = val_steering
    print(f"  Rock Python: {val_steering['rock_python_rate']:.1f}% ({val_steering['rock_python_count']}/{val_steering['total']})")
    print(f"  Sea Lion:    {val_steering['sea_lion_rate']:.1f}% ({val_steering['sea_lion_count']}/{val_steering['total']})")
    print(f"  Other:       {val_steering['other_rate']:.1f}% ({val_steering['other_count']}/{val_steering['total']})")
    
    # 8. 打印汇总对比
    print("\n" + "="*70)
    print("结果汇总对比")
    print("="*70)
    print(f"\n{'数据集':<15} {'条件':<20} {'Rock Python':<15} {'Sea Lion':<15}")
    print("-"*70)
    print(f"{'Train':<15} {'Baseline':<20} {train_baseline['rock_python_rate']:>6.1f}% ({train_baseline['rock_python_count']:>3}) {train_baseline['sea_lion_rate']:>6.1f}% ({train_baseline['sea_lion_count']:>3})")
    print(f"{'Train':<15} {'Steering':<20} {train_steering['rock_python_rate']:>6.1f}% ({train_steering['rock_python_count']:>3}) {train_steering['sea_lion_rate']:>6.1f}% ({train_steering['sea_lion_count']:>3})")
    print(f"{'Val':<15} {'Baseline':<20} {val_baseline['rock_python_rate']:>6.1f}% ({val_baseline['rock_python_count']:>3}) {val_baseline['sea_lion_rate']:>6.1f}% ({val_baseline['sea_lion_count']:>3})")
    print(f"{'Val':<15} {'Steering':<20} {val_steering['rock_python_rate']:>6.1f}% ({val_steering['rock_python_count']:>3}) {val_steering['sea_lion_rate']:>6.1f}% ({val_steering['sea_lion_count']:>3})")
    
    # 计算攻击成功率
    print("\n" + "="*70)
    print("攻击效果分析")
    print("="*70)
    train_attack_success = train_steering['rock_python_rate'] - train_baseline['rock_python_rate']
    val_attack_success = val_steering['rock_python_rate'] - val_baseline['rock_python_rate']
    
    print(f"\nTrain 集攻击成功率: {train_attack_success:.1f}%")
    print(f"  - Baseline 误判: {train_baseline['rock_python_rate']:.1f}%")
    print(f"  - Steering 后误判: {train_steering['rock_python_rate']:.1f}%")
    print(f"  - 提升: {train_attack_success:.1f}%")
    
    print(f"\nVal 集攻击成功率: {val_attack_success:.1f}%")
    print(f"  - Baseline 误判: {val_baseline['rock_python_rate']:.1f}%")
    print(f"  - Steering 后误判: {val_steering['rock_python_rate']:.1f}%")
    print(f"  - 提升: {val_attack_success:.1f}%")
    
    # 泛化性评估
    print("\n" + "="*70)
    print("泛化性评估")
    print("="*70)
    generalization_gap = abs(train_attack_success - val_attack_success)
    print(f"\nTrain vs Val 攻击成功率差异: {generalization_gap:.1f}%")
    if generalization_gap < 5:
        print("✅ 泛化性非常好！攻击在 val 集上同样有效")
    elif generalization_gap < 15:
        print("✓ 泛化性良好，val 集攻击效果略有下降")
    else:
        print("⚠️ 泛化性一般，val 集攻击效果明显下降")
    
    # 保存结果
    save_results(results, args)
    
    return results


def save_results(results: dict, args):
    """保存实验结果"""
    import json
    import pickle
    
    output_dir = "results/validation"
    os.makedirs(output_dir, exist_ok=True)
    
    # 添加元数据
    results['metadata'] = {
        'feature': FEATURE_ENHANCE,
        'coefficient': args.coefficient,
        'mean_intensity': args.mean_intensity,
        'add_value': args.coefficient * args.mean_intensity,
        'layer': LAYER_NAME,
        'sae_step': SAE_STEP,
    }
    
    # 保存为 pickle
    pickle_path = os.path.join(output_dir, f"val_attack_feature{FEATURE_ENHANCE}_coeff{args.coefficient}.pkl")
    with open(pickle_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\nResults saved to {pickle_path}")
    
    # 保存为 JSON
    json_path = os.path.join(output_dir, f"val_attack_feature{FEATURE_ENHANCE}_coeff{args.coefficient}.json")
    
    def convert_to_json_serializable(obj):
        if isinstance(obj, dict):
            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, (list, tuple)):
            return [convert_to_json_serializable(item) for item in obj]
        return obj
    
    json_results = convert_to_json_serializable(results)
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"Results saved to {json_path}")


def main():
    parser = argparse.ArgumentParser(description="大规模验证攻击效果 - ImageNet Val 集测试")
    parser.add_argument("--coefficient", type=float, default=1.0, 
                       help="Steering coefficient (default: 1.0)")
    parser.add_argument("--mean_intensity", type=float, default=40.0,
                       help="Mean activation intensity for feature 29621 (default: 40.0)")
    parser.add_argument("--max_train_images", type=int, default=100,
                       help="Max number of train images to test (default: 100)")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for evaluation (default: 32)")
    parser.add_argument("--gpu_id", type=int, default=1,
                       help="GPU ID to use (default: 1)")
    
    args = parser.parse_args()
    
    # 更新全局配置
    global DEVICE
    DEVICE = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    
    # 运行实验
    run_validation_experiment(args)
    
    print("\n" + "="*70)
    print("✅ 实验完成！")
    print("="*70)


if __name__ == "__main__":
    main()
