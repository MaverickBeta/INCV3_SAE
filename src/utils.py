import torch
import numpy as np
import random
import os

def set_seed(seed):
    """固定随机种子，保证实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def get_device():
    """获取设备，优先使用空闲的 GPU"""
    # 这里可以加入更复杂的显存检测逻辑，简单起见先默认 cuda
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def ensure_dir(path):
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path)