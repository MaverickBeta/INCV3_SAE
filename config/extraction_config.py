import os

# === 路径配置 ===
# 根据你的 ls 结果，ImageNet 在上一级目录
# absolute path 是从根目录开始的完整路径，relative path 是相对于当前文件的路径 os.path.abspath(__file__) 就是获取当前文件的绝对路径，os.path.dirname 就是获取目录部分
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGENET_ROOT = os.path.join(os.path.dirname(PROJECT_ROOT), "imagenet")
TRAIN_DIR = os.path.join(IMAGENET_ROOT, "train")

# 激活值保存路径
SAVE_DIR = os.path.join(PROJECT_ROOT, "data", "activations")

# === 提取配置 ===
BATCH_SIZE = 32         # 根据显存调整，3090 24G 可以开大点，比如 64 或 128
NUM_WORKERS = 8         # 数据加载线程数
MAX_SAMPLES = 100_000   # 你想提取多少个 Patch (注意是 Token 数还是图片数，这里指图片数)
SHARD_SIZE = 2000       # 每处理多少张图片存一个文件 (防止单个文件过大)

# === 目标层配置 ===
# 格式: '层名': '保存时的子文件夹名'
TARGET_LAYERS = {
    'Mixed_5d': 'mixed_5d_texture',   # Control: 浅层
    'Mixed_6e': 'mixed_6e_mid',       # Primary: 中层 (SAE 重点)
    'Mixed_7c': 'mixed_7c_high'       # Secondary: 高层
}

# === 随机种子 ===
SEED = 42