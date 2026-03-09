#!/usr/bin/env python3
"""
[实验 2] 特征主导性操纵与注入实验 (Latent Feature Steering / Enhancement on Clean Images)

核心思路：
【主动诱导/无中生有】基于完全纯净的图像输入（没有任何 PGD 对抗扰动的纯洁 Sea Lion 海狮图像），模型原本可将其正确分类。
我们在模型正向推理的隐藏层中，人为强制“注入和放大”代表 Rock Python（蟒蛇）的语义特征（如特征 29621）。
目的是探究：这些单一/少数几个特征是否具备极其纯粹和压倒性的话语权（因果强制力）？
能否仅凭隐藏层注射这点特征脑电波，就凭空让模型产生视觉上的分类幻觉，把眼前纯白无瑕的海狮一口咬定是蟒蛇？

实验内容：
1. 增强注入 (Steering)：向指定 Feature 中注入 coefficient * mean_intensity 的伪造激活强度
2. 对比归零 (Ablation Control)：将指定 Features 归零作为基础参考对照
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import numpy as np
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
from PIL import Image
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sae_core.model import TopKAutoencoder
import config.extraction_config as cfg


# ============ 配置 ============
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
LAYER_NAME = "Mixed_7c"
SAE_STEP = 30000

# 目标类别
CLASS_INFO = {
    62: {"wnid": "n01748264", "name": "Rock Python", "label": "Rock Python"},
    150: {"wnid": "n02077923", "name": "Sea Lion", "label": "Sea Lion"},
}

# Feature 配置
FEATURE_ENHANCE = 29621  # 要增强的 feature
FEATURES_ZERO = [25224, 3030, 19624, 8576, 5171]  # 要归零的 features

# Mean Activation Intensities (从 notebook 分析得到的值)
# feature 29621 的 Mean Activation Intensity ~40
FEATURE_MEAN_INTENSITIES = {
    29621: 40.0,  # 用户提到的约40
    25224: 10.0,  # 估计值，需要根据实际情况调整
    3030: 10.0,
    19624: 10.0,
    8576: 10.0,
    5171: 10.0,
}

# 增强系数
ENHANCE_COEFFICIENTS = [1, 5, 10]

# 图片预处理
TRANSFORM = transforms.Compose([
    transforms.Resize(299),
    transforms.CenterCrop(299),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ============ 类定义 ============

class MeanIntensitySteeringHook:
    """
    基于 Mean Activation Intensity 的 Feature Steering Hook
    
    Steering 规则：
    - 增强：在 hidden output 的指定 feature 上添加 coefficient * mean_intensity
    - 归零：将指定 feature 的 hidden output 设为 0
    """
    def __init__(self, sae_model, x_mean, x_std, device, 
                 steer_features: Dict[int, float], mean_intensities: Dict[int, float]):
        """
        Args:
            sae_model: 训练好的 SAE 模型
            x_mean, x_std: 训练时的归一化统计量
            device: 运行设备
            steer_features: {feature_idx: coefficient}，coefficient=0 表示归零
            mean_intensities: {feature_idx: mean_activation_intensity}
        """
        self.sae = sae_model
        self.x_mean = x_mean.to(device)
        self.x_std = x_std.to(device)
        self.device = device
        self.steer_features = steer_features
        self.mean_intensities = mean_intensities
        self.hook_handle = None
        
    def hook_fn(self, module, input, output):
        """
        Hook 函数：拦截 CNN 输出，通过 SAE 编码-修改-解码
        
        Args:
            output: CNN 层输出 [B, C, H, W]
        Returns:
            modified_output: 经过 SAE steering 后的特征 [B, C, H, W]
        """
        original_shape = output.shape
        B, C, H, W = original_shape
        
        # 1. 展平并归一化
        flat_act = output.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - self.x_mean) / self.x_std
        
        # 2. SAE 编码
        with torch.no_grad():
            z = self.sae.encode(flat_act_norm)  # [B*H*W, d_lat]
            
            # 3. Feature Steering：修改指定特征的强度
            for feat_idx, coeff in self.steer_features.items():
                if feat_idx >= z.shape[1]:
                    continue
                    
                mean_intensity = self.mean_intensities.get(feat_idx, 10.0)
                
                if coeff == 0:
                    # 归零：将该 feature 的 activation 设为 0
                    z[:, feat_idx] = 0
                else:
                    # 增强：添加 coefficient * mean_intensity
                    z[:, feat_idx] += coeff * mean_intensity
            
            # 4. SAE 解码
            x_reconstruct_norm = z @ self.sae.W_dec + self.sae.b_dec
            
        # 5. 反归一化并恢复形状
        x_reconstruct = x_reconstruct_norm * self.x_std + self.x_mean
        modified_output = x_reconstruct.view(B, H, W, C).permute(0, 3, 1, 2)
        
        return modified_output
    
    def register(self, target_module):
        """注册 Hook"""
        self.hook_handle = target_module.register_forward_hook(self.hook_fn)
        
    def remove(self):
        """移除 Hook"""
        if self.hook_handle:
            self.hook_handle.remove()


class SAESteeringExperiment:
    """
    SAE Feature Steering 实验主类
    """
    def __init__(self, cnn_model, sae_model, x_mean, x_std, layer_name: str, device):
        self.cnn = cnn_model
        self.sae = sae_model
        self.x_mean = x_mean
        self.x_std = x_std
        self.layer_name = layer_name
        self.device = device
        
        # 找到目标层
        self.target_module = None
        for name, module in self.cnn.named_children():
            if name == layer_name:
                self.target_module = module
                break
        if self.target_module is None:
            raise ValueError(f"Layer {layer_name} not found in model")
    
    def load_images(self, image_dir: str, max_images: int = 100) -> torch.Tensor:
        """从目录加载图片"""
        image_files = sorted([
            os.path.join(image_dir, f) 
            for f in os.listdir(image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])[:max_images]
        
        tensors = []
        for path in image_files:
            try:
                img = Image.open(path).convert('RGB')
                tensors.append(TRANSFORM(img))
            except Exception as e:
                print(f"Error loading {path}: {e}")
        
        if not tensors:
            raise ValueError(f"No valid images found in {image_dir}")
        
        return torch.stack(tensors)
    
    def evaluate_steering(self, images: torch.Tensor, 
                          steer_features: Dict[int, float],
                          experiment_name: str) -> Dict[str, float]:
        """
        评估 steering 效果
        
        Args:
            images: 图片批次 [B, 3, H, W]
            steer_features: {feature_idx: coefficient}
            experiment_name: 实验名称（用于打印）
            
        Returns:
            results: {'rock_python_rate': x, 'sea_lion_rate': y, 'other_rate': z}
        """
        images = images.to(self.device)
        
        # 创建 Hook
        hook = MeanIntensitySteeringHook(
            self.sae, self.x_mean, self.x_std, 
            self.device, steer_features, FEATURE_MEAN_INTENSITIES
        )
        
        # 前向传播
        hook.register(self.target_module)
        with torch.no_grad():
            logits = self.cnn(images)
        hook.remove()
        
        # 获取预测结果
        predictions = logits.argmax(dim=1).cpu().numpy()
        total = len(predictions)
        
        # 统计各类识别率
        rock_python_count = np.sum(predictions == 62)
        sea_lion_count = np.sum(predictions == 150)
        other_count = total - rock_python_count - sea_lion_count
        
        results = {
            'rock_python_count': int(rock_python_count),
            'sea_lion_count': int(sea_lion_count),
            'other_count': int(other_count),
            'rock_python_rate': rock_python_count / total * 100,
            'sea_lion_rate': sea_lion_count / total * 100,
            'other_rate': other_count / total * 100,
            'total': total
        }
        
        return results
    
    def run_baseline(self, images: torch.Tensor) -> Dict[str, float]:
        """运行 baseline（无 steering）"""
        return self.evaluate_steering(images, {}, "Baseline")
    
    def run_enhancement_experiment(self, images: torch.Tensor) -> Dict:
        """
        实验1：增强 Feature 29621
        coefficient = 1, 5, 10
        """
        print("\n" + "="*70)
        print(f"实验1：增强 Feature {FEATURE_ENHANCE}")
        print(f"Mean Activation Intensity: {FEATURE_MEAN_INTENSITIES[FEATURE_ENHANCE]}")
        print("="*70)
        
        results = {}
        
        # Baseline
        print("\n[Baseline - 无 steering]")
        baseline = self.run_baseline(images)
        results['baseline'] = baseline
        print(f"  Rock Python: {baseline['rock_python_rate']:.1f}% ({baseline['rock_python_count']}/{baseline['total']})")
        print(f"  Sea Lion:    {baseline['sea_lion_rate']:.1f}% ({baseline['sea_lion_count']}/{baseline['total']})")
        print(f"  Other:       {baseline['other_rate']:.1f}% ({baseline['other_count']}/{baseline['total']})")
        
        # 不同 coefficient
        for coeff in ENHANCE_COEFFICIENTS:
            print(f"\n[Enhancement - Feature {FEATURE_ENHANCE}, coefficient={coeff}]")
            print(f"  添加值: {coeff} × {FEATURE_MEAN_INTENSITIES[FEATURE_ENHANCE]} = {coeff * FEATURE_MEAN_INTENSITIES[FEATURE_ENHANCE]:.1f}")
            
            steer_features = {FEATURE_ENHANCE: coeff}
            result = self.evaluate_steering(images, steer_features, f"Enhancement_{coeff}")
            results[f'enhance_{coeff}'] = result
            
            print(f"  Rock Python: {result['rock_python_rate']:.1f}% ({result['rock_python_count']}/{result['total']})")
            print(f"  Sea Lion:    {result['sea_lion_rate']:.1f}% ({result['sea_lion_count']}/{result['total']})")
            print(f"  Other:       {result['other_rate']:.1f}% ({result['other_count']}/{result['total']})")
        
        return results
    
    def run_zero_out_experiment(self, images: torch.Tensor) -> Dict:
        """
        实验2：归零 Features [25224, 3030, 19624, 8576, 5171]
        """
        print("\n" + "="*70)
        print("实验2：归零 Features")
        print(f"Features: {FEATURES_ZERO}")
        print("="*70)
        
        results = {}
        
        # Baseline
        print("\n[Baseline - 无 steering]")
        baseline = self.run_baseline(images)
        results['baseline'] = baseline
        print(f"  Rock Python: {baseline['rock_python_rate']:.1f}% ({baseline['rock_python_count']}/{baseline['total']})")
        print(f"  Sea Lion:    {baseline['sea_lion_rate']:.1f}% ({baseline['sea_lion_count']}/{baseline['total']})")
        print(f"  Other:       {baseline['other_rate']:.1f}% ({baseline['other_count']}/{baseline['total']})")
        
        # 单独归零每个 feature
        for feat_idx in FEATURES_ZERO:
            print(f"\n[Zero Out - Feature {feat_idx}]")
            
            steer_features = {feat_idx: 0}
            result = self.evaluate_steering(images, steer_features, f"Zero_{feat_idx}")
            results[f'zero_{feat_idx}'] = result
            
            print(f"  Rock Python: {result['rock_python_rate']:.1f}% ({result['rock_python_count']}/{result['total']})")
            print(f"  Sea Lion:    {result['sea_lion_rate']:.1f}% ({result['sea_lion_count']}/{result['total']})")
            print(f"  Other:       {result['other_rate']:.1f}% ({result['other_count']}/{result['total']})")
        
        # 同时归零所有 features
        print(f"\n[Zero Out - All Features {FEATURES_ZERO}]")
        steer_features = {feat_idx: 0 for feat_idx in FEATURES_ZERO}
        result = self.evaluate_steering(images, steer_features, "Zero_All")
        results['zero_all'] = result
        
        print(f"  Rock Python: {result['rock_python_rate']:.1f}% ({result['rock_python_count']}/{result['total']})")
        print(f"  Sea Lion:    {result['sea_lion_rate']:.1f}% ({result['sea_lion_count']}/{result['total']})")
        print(f"  Other:       {result['other_rate']:.1f}% ({result['other_count']}/{result['total']})")
        
        return results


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
    ckpt_path = f"/Data_share/hongyi/INCV3_SAE/models/sae_checkpoints/{layer_name}/step_{step}.pt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"SAE checkpoint not found: {ckpt_path}")
    
    print(f"Loading SAE from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    sae_config = ckpt['config']
    
    sae = TopKAutoencoder(sae_config['d_in'], sae_config['d_lat'], sae_config['k'])
    sae.load_state_dict(ckpt['model_state_dict'])
    sae.eval().to(device)
    
    x_mean = ckpt['x_mean'].to(device)
    x_std = ckpt['x_std'].to(device)
    
    print(f"SAE loaded: d_in={sae_config['d_in']}, d_lat={sae_config['d_lat']}, k={sae_config['k']}")
    
    return cnn, sae, x_mean, x_std


def print_summary(enhance_results: Dict, zero_results: Dict):
    """打印实验结果汇总"""
    print("\n" + "="*70)
    print("实验结果汇总")
    print("="*70)
    
    # 实验1 汇总
    print("\n【实验1：增强 Feature 29621】")
    print("-" * 50)
    print(f"{'Condition':<25} {'Rock Python':<15} {'Sea Lion':<15}")
    print("-" * 50)
    
    baseline = enhance_results['baseline']
    print(f"{'Baseline':<25} {baseline['rock_python_rate']:>6.1f}% ({baseline['rock_python_count']:>3}) "
          f"{baseline['sea_lion_rate']:>6.1f}% ({baseline['sea_lion_count']:>3})")
    
    for coeff in ENHANCE_COEFFICIENTS:
        result = enhance_results[f'enhance_{coeff}']
        print(f"{'coeff=' + str(coeff):<25} {result['rock_python_rate']:>6.1f}% ({result['rock_python_count']:>3}) "
              f"{result['sea_lion_rate']:>6.1f}% ({result['sea_lion_count']:>3})")
    
    # 实验2 汇总
    print("\n【实验2：归零 Features】")
    print("-" * 50)
    print(f"{'Condition':<25} {'Rock Python':<15} {'Sea Lion':<15}")
    print("-" * 50)
    
    baseline = zero_results['baseline']
    print(f"{'Baseline':<25} {baseline['rock_python_rate']:>6.1f}% ({baseline['rock_python_count']:>3}) "
          f"{baseline['sea_lion_rate']:>6.1f}% ({baseline['sea_lion_count']:>3})")
    
    for feat_idx in FEATURES_ZERO:
        result = zero_results[f'zero_{feat_idx}']
        print(f"{'Zero ' + str(feat_idx):<25} {result['rock_python_rate']:>6.1f}% ({result['rock_python_count']:>3}) "
              f"{result['sea_lion_rate']:>6.1f}% ({result['sea_lion_count']:>3})")
    
    result = zero_results['zero_all']
    print(f"{'Zero All':<25} {result['rock_python_rate']:>6.1f}% ({result['rock_python_count']:>3}) "
          f"{result['sea_lion_rate']:>6.1f}% ({result['sea_lion_count']:>3})")


def save_results(enhance_results: Dict, zero_results: Dict, output_dir: str = "results/steering"):
    """保存实验结果到文件"""
    import json
    import pickle
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存为 pickle
    results_dict = {
        'experiment_1_enhancement': {
            'feature_enhanced': FEATURE_ENHANCE,
            'mean_intensity': FEATURE_MEAN_INTENSITIES[FEATURE_ENHANCE],
            'coefficients': ENHANCE_COEFFICIENTS,
            'results': enhance_results
        },
        'experiment_2_zero_out': {
            'features_zeroed': FEATURES_ZERO,
            'results': zero_results
        },
        'metadata': {
            'layer': LAYER_NAME,
            'sae_step': SAE_STEP,
            'device': str(DEVICE),
            'input_images': 'D_clean_sealion (100 Pure Sea Lion images)'
        }
    }
    
    pickle_path = os.path.join(output_dir, f"steering_mean_intensity_{LAYER_NAME}.pkl")
    with open(pickle_path, 'wb') as f:
        pickle.dump(results_dict, f)
    print(f"\nResults saved to {pickle_path}")
    
    # 保存为 JSON（便于查看）
    json_path = os.path.join(output_dir, f"steering_mean_intensity_{LAYER_NAME}.json")
    
    # 转换为可 JSON 序列化的格式
    json_results = {
        'experiment_1_enhancement': {
            'feature_enhanced': FEATURE_ENHANCE,
            'mean_intensity': FEATURE_MEAN_INTENSITIES[FEATURE_ENHANCE],
            'coefficients': ENHANCE_COEFFICIENTS,
            'results': {k: {sk: float(sv) if isinstance(sv, (int, float, np.number)) else sv 
                          for sk, sv in v.items()} 
                       for k, v in enhance_results.items()}
        },
        'experiment_2_zero_out': {
            'features_zeroed': FEATURES_ZERO,
            'results': {k: {sk: float(sv) if isinstance(sv, (int, float, np.number)) else sv 
                          for sk, sv in v.items()} 
                       for k, v in zero_results.items()}
        },
        'metadata': results_dict['metadata']
    }
    
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"Results saved to {json_path}")


def main():
    parser = argparse.ArgumentParser(description="[实验2: 特征操纵注入] Active Latent Feature Steering and Hallucination Induction on Clean Images")
    parser.add_argument("--gpu_id", type=int, default=1, help="GPU ID to use")
    parser.add_argument("--max_images", type=int, default=100, help="Maximum number of images to test")
    parser.add_argument("--layer", type=str, default="Mixed_7c", help="Target layer name")
    parser.add_argument("--sae_step", type=int, default=30000, help="SAE checkpoint step")
    parser.add_argument("--mean_intensity_29621", type=float, default=40.0, 
                       help="Mean activation intensity for feature 29621")
    args = parser.parse_args()
    
    # 更新配置
    global DEVICE, LAYER_NAME, SAE_STEP
    DEVICE = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    LAYER_NAME = args.layer
    SAE_STEP = args.sae_step
    FEATURE_MEAN_INTENSITIES[FEATURE_ENHANCE] = args.mean_intensity_29621
    
    print("="*70)
    print("SAE Feature Steering Experiment")
    print("基于 Mean Activation Intensity 的 Feature Steering")
    print("="*70)
    
    # 1. 加载模型
    cnn, sae, x_mean, x_std = load_models(LAYER_NAME, SAE_STEP, DEVICE)
    
    # 2. 创建实验器
    experiment = SAESteeringExperiment(cnn, sae, x_mean, x_std, LAYER_NAME, DEVICE)
    
    # 3. 加载图片
    image_dir = "/Data_share/hongyi/CGNC_Targeted_Adversarial_Attacks/python_sea_lion/D_clean_sealion"
    print(f"\n加载图片: {image_dir}")
    images = experiment.load_images(image_dir, max_images=args.max_images)
    print(f"加载了 {images.shape[0]} 张图片")
    
    # 4. 运行实验1：增强
    enhance_results = experiment.run_enhancement_experiment(images)
    
    # 5. 运行实验2：归零
    zero_results = experiment.run_zero_out_experiment(images)
    
    # 6. 打印汇总
    print_summary(enhance_results, zero_results)
    
    # 7. 保存结果
    save_results(enhance_results, zero_results)
    
    print("\n" + "="*70)
    print("✅ 所有实验完成！")
    print("="*70)


if __name__ == "__main__":
    main()
