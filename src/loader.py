import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import Inception_V3_Weights

class InceptionV3Hooked(nn.Module):
    def __init__(self, device='cuda', layer_name='Mixed_6e'):
        """
        封装 InceptionV3，专门用于提取中间层激活值。
        
        Args:
            device: 运行设备 ('cuda' or 'cpu')
            layer_name: 要挂载 SAE 的层名。
                        'Mixed_5d' (中低层), 'Mixed_6e' (中高层, 推荐), 'Mixed_7c' (高层)
        """
        super().__init__()
        self.device = device
        self.layer_name = layer_name
        
        # 1. 加载预训练模型 (使用最新权重的推荐写法)
        print(f"Loading InceptionV3 with ImageNet weights...")
        self.model = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
        self.model.eval() # 及其重要！关闭 Dropout 和 AuxLogits
        self.model.to(self.device)
        
        # 2. 注册 Hook (钩子)
        self.activation = {} # 用于存储提取出的特征
        self._register_hook()

    def _get_activation(self, name):
        """Hook 函数：在前向传播时把数据拦下来"""
        def hook(model, input, output):
            # output 的形状通常是 [Batch, Channel, Height, Width]
            self.activation[name] = output.detach()
        return hook

    def _register_hook(self):
        """找到目标层并挂载 Hook"""
        found = False
        for name, module in self.model.named_children():
            if name == self.layer_name:
                module.register_forward_hook(self._get_activation(name))
                print(f"✅ Hook registered on layer: {name}")
                found = True
                break
        
        if not found:
            # 如果没找到顶层模块，尝试递归查找 (Inception 结构比较深，有时需要更细致的查找)
            # 这里先简单处理，对于 Mixed_6e 这种顶层模块，上面的循环通常够了
            print(f"⚠️ Warning: Layer {self.layer_name} not found in top-level children.")

    def forward(self, x):
        """
        标准前向传播，但主要目的是为了触发 Hook
        """
        if x.device != torch.device(self.device):
            x = x.to(self.device)
            
        # InceptionV3 forward 会返回 (logits, aux_logits) 或者 logits
        # 我们处于 eval 模式，通常只返回 logits
        with torch.no_grad():
            output = self.model(x)
            
        return output

    def get_buffer(self):
        """
        获取当前 Hook 到的激活值，并清空缓存
        Returns:
            Tensor: [Batch, Channel, Height, Width]
        """
        if self.layer_name in self.activation:
            return self.activation[self.layer_name]
        else:
            return None

# --- 简单的测试代码 (如果直接运行此文件) ---
if __name__ == "__main__":
    # 模拟一张 299x299 的图片
    dummy_img = torch.randn(2, 3, 299, 299) # Batch size = 2
    
    # 初始化模型 (记得避开 GPU 7 !)
    model_wrapper = InceptionV3Hooked(device='cuda', layer_name='Mixed_6e')
    
    # 前向传播
    print("Running forward pass...")
    _ = model_wrapper(dummy_img)
    
    # 获取激活值
    acts = model_wrapper.get_buffer()
    
    if acts is not None:
        print(f"🎉 Success! Captured activations shape: {acts.shape}")
        # 预期输出: [2, 768, 17, 17] (对于 Mixed_6e)
        # 解释: 2张图，768个通道，17x17的空间特征图
    else:
        print("❌ Failed to capture activations.")