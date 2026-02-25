import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import Inception_V3_Weights

class HookedInceptionV3(nn.Module):
    def __init__(self, device='cuda', layer_names=None):
        """
        Args:
            layer_names: list of strings, e.g. ['Mixed_6e', 'Mixed_7c']
        """
        super().__init__()
        self.device = device
        self.layer_names = layer_names if layer_names else []
        self.activations = {} # 存储当前 Batch 的结果

        print(f"Loading InceptionV3 on {device}...")
        # 加载模型
        self.model = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)
        self.model.eval()
        self.model.to(device)
        
        # 注册 Hooks
        self._register_hooks()

    def _register_hooks(self):
        """为所有目标层注册 Hook"""
        self.hooks = []
        
        # 辅助函数：生成 Hook 函数
        def get_hook(name):
            def hook(model, input, output):
                # output.detach() 非常重要，切断梯度图，节省显存
                self.activations[name] = output.detach()
            return hook

        # 遍历模型寻找目标层
        for name, module in self.model.named_children():
            if name in self.layer_names:
                h = module.register_forward_hook(get_hook(name))
                self.hooks.append(h)
                print(f"✅ Hook registered: {name}")

    def forward(self, x):
        # 清空上一轮的缓存
        self.activations = {}
        
        if x.device != self.device:
            x = x.to(self.device)
            
        with torch.no_grad():
            _ = self.model(x)
        
        # 返回一个副本，防止被覆盖
        return self.activations.copy()
    
    def remove_hooks(self):
        for h in self.hooks:
            h.remove()