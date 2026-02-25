#!/usr/bin/env python3
"""
Feature Steering 实验运行脚本
在终端运行: python run_steering_experiment.py --layer Mixed_7c --gpu_id 0
"""

import os
import sys
import argparse
import torch
import numpy as np
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
import matplotlib.pyplot as plt

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.sae_core.model import TopKAutoencoder
from src.steering.feature_steering import FeatureSteerer
from src.steering.evaluator import SteeringEvaluator, plot_steering_results
import config.extraction_config as cfg


# ImageNet 类别定义（用于实验）
CLASS_INFO = {
    62: {"wnid": "n01748264", "name": "Rock Python"},
    150: {"wnid": "n02077923", "name": "Sea Lion"},
}

# Steering 强度设置
STRENGTHS = [-10, -5, -2, 0, 2, 5, 10]


def load_models(layer_name: str, step: int, gpu_id: int):
    """加载 CNN 和 SAE 模型"""
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载 InceptionV3
    print("Loading InceptionV3...")
    cnn = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
    cnn.eval().to(device)
    
    # 加载 SAE
    ckpt_path = f"models/sae_checkpoints/{layer_name}/step_{step}.pt"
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
    
    return cnn, sae, x_mean, x_std, device


def compute_shift_values(all_stats: dict, direction: str) -> np.ndarray:
    """
    计算特征 shift 值
    
    Args:
        all_stats: 包含各组统计信息的字典
        direction: 'py2sl' 或 'sl2py'
    """
    if direction == 'py2sl':
        clean_imp = all_stats['Python']['mean'] * all_stats['Python']['freq']
        attack_imp = all_stats['Attack Py→SL']['mean'] * all_stats['Attack Py→SL']['freq']
    else:  # sl2py
        clean_imp = all_stats['Sea Lion']['mean'] * all_stats['Sea Lion']['freq']
        attack_imp = all_stats['Attack SL→Py']['mean'] * all_stats['Attack SL→Py']['freq']
    
    return attack_imp - clean_imp


def get_top5_features(shift: np.ndarray) -> list:
    """获取 Top 5 变化特征（增强3个 + 抑制2个，或均分）"""
    enhanced = np.where(shift > 0)[0]
    suppressed = np.where(shift < 0)[0]
    
    # 各取前几个，总共5个
    top_enhanced = enhanced[np.argsort(shift[enhanced])[::-1][:3]]
    top_suppressed = suppressed[np.argsort(shift[suppressed])[:2]]
    
    return np.concatenate([top_enhanced, top_suppressed]).tolist()


def run_experiment(args):
    """主实验流程"""
    
    # 1. 加载模型
    cnn, sae, x_mean, x_std, device = load_models(
        args.layer, args.sae_step, args.gpu_id
    )
    
    # 2. 创建 Steerer
    steerer = FeatureSteerer(cnn, sae, x_mean, x_std, args.layer, device)
    
    # 3. 准备图片预处理
    transform = transforms.Compose([
        transforms.Resize(299),
        transforms.CenterCrop(299),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # 4. 加载或计算统计信息（用于确定 Top 5 features）
    print("\n" + "="*60)
    print("Computing feature shift statistics...")
    print("="*60)
    
    # 从之前保存的 pickle 文件加载，或重新计算
    stats_path = f"results/shift_analysis_{args.layer}.pkl"
    if os.path.exists(stats_path):
        import pickle
        with open(stats_path, 'rb') as f:
            all_stats = pickle.load(f)
        print(f"Loaded stats from {stats_path}")
    else:
        print(f"Stats file not found at {stats_path}")
        print("Please run the notebook cell that saves shift_analysis first!")
        return
    
    # 5. 确定两个方向的 Top 5 features
    shift_py2sl = compute_shift_values(all_stats, 'py2sl')
    shift_sl2py = compute_shift_values(all_stats, 'sl2py')
    
    top5_py2sl = get_top5_features(shift_py2sl)
    top5_sl2py = get_top5_features(shift_sl2py)
    
    print(f"\nPython→SeaLion Top 5 features: {top5_py2sl}")
    print(f"SeaLion→Python Top 5 features: {top5_sl2py}")
    
    # 6. 加载 Clean Rock Python 图片
    print("\n" + "="*60)
    print("Loading Clean Rock Python images...")
    print("="*60)
    
    # 从 data/python_sea_lion/A_clean_python 加载
    image_dir = os.path.join(cfg.PROJECT_ROOT, "data", "python_sea_lion", "A_clean_python")
    if not os.path.exists(image_dir):
        print(f"Image directory not found: {image_dir}")
        print("Trying alternative path...")
        image_dir = os.path.join(cfg.PROJECT_ROOT, "data", "python_sea_lion", "D_clean_sealion")
    
    evaluator = SteeringEvaluator(steerer, 
                                   source_class_id=62,  # Rock Python
                                   target_class_id=150,  # Sea Lion
                                   transform=transform)
    
    images = evaluator.load_images(image_dir, max_images=args.max_images)
    print(f"Loaded {images.shape[0]} images")
    
    # 7. 实验 1：Python→SeaLion 的 Top 5 features 在 Rock Python 上的 steering
    print("\n" + "="*60)
    print("Experiment 1: Python→SeaLion Top 5 features on Rock Python")
    print("="*60)
    
    results_py2sl = evaluator.evaluate_multiple_features(
        images, top5_py2sl, STRENGTHS
    )
    
    # 8. 实验 2：SeaLion→Python 的 Top 5 features 在 Rock Python 上的 steering
    print("\n" + "="*60)
    print("Experiment 2: SeaLion→Python Top 5 features on Rock Python")
    print("="*60)
    
    results_sl2py = evaluator.evaluate_multiple_features(
        images, top5_sl2py, STRENGTHS
    )
    
    # 9. 可视化结果
    print("\n" + "="*60)
    print("Generating visualizations...")
    print("="*60)
    
    os.makedirs("results/steering", exist_ok=True)
    
    # 图 1: Python→SeaLion Top 5 features
    plot_steering_results(
        results_py2sl, top5_py2sl, STRENGTHS,
        title=f"Feature Steering: Py→SL Top 5 on Rock Python ({args.layer})",
        save_path=f"results/steering/py2sl_top5_{args.layer}.png"
    )
    
    # 图 2: SeaLion→Python Top 5 features
    plot_steering_results(
        results_sl2py, top5_sl2py, STRENGTHS,
        title=f"Feature Steering: SL→Py Top 5 on Rock Python ({args.layer})",
        save_path=f"results/steering/sl2py_top5_{args.layer}.png"
    )
    
    # 10. 保存结果
    results_dict = {
        'py2sl': {
            'top5_features': top5_py2sl,
            'results': results_py2sl,
            'strengths': STRENGTHS
        },
        'sl2py': {
            'top5_features': top5_sl2py,
            'results': results_sl2py,
            'strengths': STRENGTHS
        },
        'metadata': {
            'layer': args.layer,
            'num_images': images.shape[0],
            'source_class': 'Rock Python (62)',
            'target_class': 'Sea Lion (150)'
        }
    }
    
    import pickle
    results_path = f"results/steering/steering_results_{args.layer}.pkl"
    with open(results_path, 'wb') as f:
        pickle.dump(results_dict, f)
    print(f"\nResults saved to {results_path}")
    
    # 打印关键发现
    print("\n" + "="*60)
    print("Key Findings Summary")
    print("="*60)
    
    for direction, label in [('py2sl', 'Py→SL'), ('sl2py', 'SL→Py')]:
        print(f"\n{label} Top 5 Features:")
        features = results_dict[direction]['top5_features']
        for feat in features:
            max_misclass = max(
                results_dict[direction]['results'][feat][s]['target_rate'] 
                for s in STRENGTHS
            )
            print(f"  Feature {feat}: Max target misclassification = {max_misclass:.1f}%")
    
    print("\n✅ Experiment completed!")


def main():
    parser = argparse.ArgumentParser(description="Feature Steering Experiment")
    parser.add_argument("--layer", type=str, default="Mixed_7c", 
                       help="Target layer name (e.g., Mixed_7c, Mixed_6e)")
    parser.add_argument("--sae_step", type=int, default=30000,
                       help="SAE checkpoint step")
    parser.add_argument("--gpu_id", type=int, default=0,
                       help="GPU ID to use")
    parser.add_argument("--max_images", type=int, default=100,
                       help="Maximum number of images to test")
    
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
