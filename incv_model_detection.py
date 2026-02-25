import torch
import torch.nn as nn
import torchvision.models as models

# 1. 加载预训练的 InceptionV3
# weights='DEFAULT' 会自动下载 ImageNet 的预训练权重
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)

# 2. 设置为评估模式 (非常重要！)
# 这会关闭 Dropout 和 BatchNorm 的更新，同时也会禁用 Auxiliary Classifier
model.eval()

print("模型加载成功！")

# 3. 查看模型结构，寻找适合挂载 SAE 的层
# InceptionV3 的层命名通常是 Mixed_5b, Mixed_5c, ..., Mixed_6a, ... Mixed_7c
# 咱们打印一下子模块的名称，方便你理解

print("\n--- InceptionV3 的主要模块 ---")
for name, module in model.named_children():
    # 过滤掉一些简单的激活函数或单独的层，只看主要的大块
    if "Mixed" in name or "Conv2d" in name or "fc" in name:
        print(f"层名称: {name} | 类型: {type(module).__name__}")

# --- 简单测试一下前向传播 ---
# InceptionV3 默认输入尺寸是 299x299
dummy_input = torch.randn(1, 3, 299, 299)

# 正常的前向传播
with torch.no_grad():
    output = model(dummy_input)
    
print(f"\n输出形状: {output.shape}") # 应该是 [1, 1000] (ImageNet 1000类)