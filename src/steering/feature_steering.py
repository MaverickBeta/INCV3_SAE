"""
Feature Steering 核心实现
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple


class SteeringHook:
    """
    用于在模型前向传播时拦截并修改 SAE 特征的 Hook
    """
    def __init__(self, sae_model, x_mean, x_std, device, 
                 steer_feature_idx: int, steer_strength: float):
        """
        Args:
            sae_model: 训练好的 SAE 模型
            x_mean, x_std: 训练时的归一化统计量
            device: 运行设备
            steer_feature_idx: 要 steering 的特征索引
            steer_strength: steering 强度（相对于 mean intensity=1 的倍数）
        """
        self.sae = sae_model
        self.x_mean = x_mean.to(device)
        self.x_std = x_std.to(device)
        self.device = device
        self.steer_feature_idx = steer_feature_idx
        self.steer_strength = steer_strength
        self.hook_handle = None
        
    def hook_fn(self, module, input, output):
        """
        Hook 函数：拦截 CNN 输出，通过 SAE 编码-修改-解码，返回修改后的特征
        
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
            # 假设 mean intensity = 1 对应 strength = 1
            # 我们在该特征上添加 steer_strength
            if self.steer_feature_idx is not None:
                z[:, self.steer_feature_idx] += self.steer_strength
            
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


class FeatureSteerer:
    """
    对图片批次进行 Feature Steering 的封装类
    """
    def __init__(self, cnn_model, sae_model, x_mean, x_std, 
                 layer_name: str, device):
        """
        Args:
            cnn_model: InceptionV3 模型
            sae_model: 训练好的 SAE 模型
            x_mean, x_std: SAE 训练时的归一化统计量
            layer_name: 要挂载 Hook 的层名（如 'Mixed_7c'）
            device: 运行设备
        """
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
    
    def steer_single_image(self, image_tensor: torch.Tensor,
                           feature_idx: int, 
                           strength: float) -> torch.Tensor:
        """
        对单张图片进行 feature steering
        
        Args:
            image_tensor: 输入图片 [3, H, W] 或 [1, 3, H, W]
            feature_idx: 要修改的特征索引
            strength: steering 强度
            
        Returns:
            logits: 模型输出 logits [num_classes]
        """
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.to(self.device)
        
        # 创建 Hook
        hook = SteeringHook(
            self.sae, self.x_mean, self.x_std, 
            self.device, feature_idx, strength
        )
        
        # 前向传播
        hook.register(self.target_module)
        with torch.no_grad():
            logits = self.cnn(image_tensor)
        hook.remove()
        
        return logits.squeeze(0)  # [num_classes]
    
    def steer_batch(self, images: torch.Tensor,
                    feature_idx: int,
                    strength: float) -> torch.Tensor:
        """
        对批次图片进行 feature steering
        
        Args:
            images: 输入图片批次 [B, 3, H, W]
            feature_idx: 要修改的特征索引
            strength: steering 强度
            
        Returns:
            logits: 模型输出 logits [B, num_classes]
        """
        images = images.to(self.device)
        
        hook = SteeringHook(
            self.sae, self.x_mean, self.x_std,
            self.device, feature_idx, strength
        )
        
        hook.register(self.target_module)
        with torch.no_grad():
            logits = self.cnn(images)
        hook.remove()
        
        return logits  # [B, num_classes]
