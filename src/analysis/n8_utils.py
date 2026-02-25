import torch
from torchvision import transforms
from PIL import Image

# === 目标类别定义 ===
# 来源于 ILSVRC2012 官方映射
TARGET_CLASSES = {
    150: {"wnid": "n02077923", "label": "Sea Lion (150)"},
    426: {"wnid": "n03930313", "label": "Patio (426)"},
    843: {"wnid": "n04347754", "label": "Swing (843)"},
    715: {"wnid": "n03937543", "label": "Pickelhaube (715)"},
    952: {"wnid": "n07745940", "label": "Fig (952)"},
    507: {"wnid": "n03291819", "label": "Elec. Loco (507)"},
    590: {"wnid": "n03483316", "label": "Handheld PC (590)"},
    62:  {"wnid": "n01748264", "label": "Rock Python (62)"}
}

ORDERED_IDS = [150, 426, 843, 715, 952, 507, 590, 62]

# === 特征提取器 ===
class FeatureExtractor:
    def __init__(self, model, sae, layer_name, device):
        self.model = model
        self.sae = sae
        self.layer_name = layer_name
        self.device = device
        self.hook_handle = None
        self.activation = None

    def hook_fn(self, module, input, output):
        # 拦截中间层输出
        self.activation = output.detach()

    def register(self):
        found = False
        for name, module in self.model.named_children():
            if name == self.layer_name:
                self.hook_handle = module.register_forward_hook(self.hook_fn)
                print(f"✅ Hooked into {name}")
                found = True
                break
        if not found:
            raise ValueError(f"Layer {self.layer_name} not found")

    def remove(self):
        if self.hook_handle:
            self.hook_handle.remove()

    def get_sae_latents(self, images, x_mean, x_std):
        """
        输入 Batch 图片，返回 SAE 的隐层激活 z
        """
        # 1. CNN Forward (获取 activation)
        with torch.no_grad():
            _ = self.model(images)
        
        act = self.activation
        B, C, H, W = act.shape
        
        # 2. Reshape & Normalize
        flat_act = act.permute(0, 2, 3, 1).reshape(-1, C)
        flat_act_norm = (flat_act - x_mean) / x_std
        
        # 3. SAE Encode (这是关键修复点！必须 no_grad)
        with torch.no_grad():
            z = self.sae.encode(flat_act_norm)
            
        # 4. Reshape back
        z_spatial = z.view(B, H, W, -1)
        
        return z_spatial

def get_transform():
    return transforms.Compose([
        transforms.Resize(299),
        transforms.CenterCrop(299),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])