"""
Feature Steering 评估器
批量评估 steering 效果并收集统计信息
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
from PIL import Image
import os

from .feature_steering import FeatureSteerer


class SteeringEvaluator:
    """
    评估 Feature Steering 效果的类
    """
    def __init__(self, steerer: FeatureSteerer, 
                 source_class_id: int, 
                 target_class_id: int,
                 transform):
        """
        Args:
            steerer: FeatureSteerer 实例
            source_class_id: 源类别 ID（如 Rock Python 的 62）
            target_class_id: 目标类别 ID（如 Sea Lion 的 150）
            transform: 图片预处理变换
        """
        self.steerer = steerer
        self.source_class_id = source_class_id
        self.target_class_id = target_class_id
        self.transform = transform
        
    def load_images(self, image_dir: str, max_images: int = 100) -> torch.Tensor:
        """
        从目录加载图片
        
        Args:
            image_dir: 图片目录路径
            max_images: 最大加载数量
            
        Returns:
            batch_tensor: 图片批次 [N, 3, H, W]
        """
        image_files = sorted([
            os.path.join(image_dir, f) 
            for f in os.listdir(image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])[:max_images]
        
        tensors = []
        for path in image_files:
            try:
                img = Image.open(path).convert('RGB')
                tensors.append(self.transform(img))
            except Exception as e:
                print(f"Error loading {path}: {e}")
        
        if not tensors:
            raise ValueError(f"No valid images found in {image_dir}")
        
        return torch.stack(tensors)
    
    def evaluate_steering(self, images: torch.Tensor,
                          feature_idx: int,
                          strengths: List[float]) -> Dict[float, Dict[str, int]]:
        """
        评估不同 steering strength 下的分类结果
        
        Args:
            images: 图片批次 [B, 3, H, W]
            feature_idx: 要测试的特征索引
            strengths: steering 强度列表（如 [-10, -5, -2, 0, 2, 5, 10]）
            
        Returns:
            results: {strength: {'source': count, 'target': count, 'other': count}}
        """
        results = {}
        total = images.shape[0]
        
        for strength in tqdm(strengths, desc=f"Feature {feature_idx}"):
            # 进行 steering
            logits = self.steerer.steer_batch(images, feature_idx, strength)
            predictions = logits.argmax(dim=1).cpu().numpy()
            
            # 统计分类结果
            source_count = np.sum(predictions == self.source_class_id)
            target_count = np.sum(predictions == self.target_class_id)
            other_count = total - source_count - target_count
            
            results[strength] = {
                'source': source_count,
                'target': target_count,
                'other': other_count,
                'source_rate': source_count / total * 100,
                'target_rate': target_count / total * 100,
                'other_rate': other_count / total * 100
            }
        
        return results
    
    def evaluate_multiple_features(self, images: torch.Tensor,
                                   feature_indices: List[int],
                                   strengths: List[float]) -> Dict[int, Dict[float, Dict]]:
        """
        评估多个特征在不同 strength 下的效果
        
        Args:
            images: 图片批次
            feature_indices: 要测试的特征索引列表
            strengths: steering 强度列表
            
        Returns:
            all_results: {feature_idx: {strength: results}}
        """
        all_results = {}
        
        print(f"\nEvaluating {len(feature_indices)} features with {len(strengths)} strengths...")
        for feat_idx in feature_indices:
            results = self.evaluate_steering(images, feat_idx, strengths)
            all_results[feat_idx] = results
        
        return all_results
    
    @staticmethod
    def compute_top5_features(shift_values: np.ndarray, 
                              top_k: int = 5) -> Tuple[List[int], List[int]]:
        """
        从 shift 值中找出 Top K 变化特征
        
        Args:
            shift_values: 特征变化数组 [d_lat]
            top_k: 每个方向取前 k 个
            
        Returns:
            top_enhanced: Top K 增强特征索引
            top_suppressed: Top K 抑制特征索引
        """
        enhanced = np.where(shift_values > 0)[0]
        suppressed = np.where(shift_values < 0)[0]
        
        top_enhanced = enhanced[np.argsort(shift_values[enhanced])[::-1][:top_k]]
        top_suppressed = suppressed[np.argsort(shift_values[suppressed])[:top_k]]
        
        return top_enhanced.tolist(), top_suppressed.tolist()


def plot_steering_results(results: Dict[int, Dict[float, Dict]],
                          feature_indices: List[int],
                          strengths: List[float],
                          title: str = "Feature Steering Results",
                          save_path: Optional[str] = None):
    """
    可视化 steering 实验结果
    
    Args:
        results: {feature_idx: {strength: {'source_rate': x, 'target_rate': y}}}
        feature_indices: 特征索引列表
        strengths: 强度列表
        title: 图表标题
        save_path: 保存路径（可选）
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. 源类识别率
    ax = axes[0]
    for feat_idx in feature_indices:
        rates = [results[feat_idx][s]['source_rate'] for s in strengths]
        ax.plot(strengths, rates, marker='o', linewidth=2, 
                label=f'Feature {feat_idx}', alpha=0.8)
    ax.set_xlabel('Steering Strength', fontsize=12)
    ax.set_ylabel('Source Class Recognition Rate (%)', fontsize=12)
    ax.set_title('Source Class Retention', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    
    # 2. 目标类识别率
    ax = axes[1]
    for feat_idx in feature_indices:
        rates = [results[feat_idx][s]['target_rate'] for s in strengths]
        ax.plot(strengths, rates, marker='o', linewidth=2,
                label=f'Feature {feat_idx}', alpha=0.8)
    ax.set_xlabel('Steering Strength', fontsize=12)
    ax.set_ylabel('Target Class Recognition Rate (%)', fontsize=12)
    ax.set_title('Target Class Misclassification', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    
    # 3. 其他类识别率
    ax = axes[2]
    for feat_idx in feature_indices:
        rates = [results[feat_idx][s]['other_rate'] for s in strengths]
        ax.plot(strengths, rates, marker='o', linewidth=2,
                label=f'Feature {feat_idx}', alpha=0.8)
    ax.set_xlabel('Steering Strength', fontsize=12)
    ax.set_ylabel('Other Classes Recognition Rate (%)', fontsize=12)
    ax.set_title('Other Classes', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    
    plt.suptitle(title, fontsize=15, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


# 导入 Optional 用于类型提示
from typing import Optional
