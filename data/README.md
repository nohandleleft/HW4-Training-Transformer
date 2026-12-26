# 数据说明

本项目使用李宏毅 ML2025 Spring HW4 的公开数据集：

- 图像 token 数据：<https://huggingface.co/datasets/lca0503/ml2025-hw4-pokemon>
- 颜色表：<https://huggingface.co/datasets/lca0503/ml2025-hw4-colormap>

## 基本统计

| 项目 | 值 |
| --- | ---: |
| 图像数量 | 792 |
| 训练集 / 验证集 / 测试集 | 632 / 80 / 80 |
| 单张图尺寸 | 20 × 20 |
| 颜色类别数 | 167 |
| 每张训练图的 token 数 | 400 |
| 测试集每条输入的 token 数 | 240（前 60%） |
| 测试目标 token 数 | 160（后 40%） |

## 数据表示

每个像素的颜色编号被当作一个 token；一张 20×20 的图就是一个长度为 400 的 token 序列。颜色编号通过 colormap 映射回 RGB 后才能显示为图片。

- `train`：`input_ids = sequence[:-1]`，`labels = sequence[1:]`，做 next-token prediction；
- `dev`：`input_ids = sequence[:-160]`，`labels = sequence[-160:]`，用于验证集 loss 和前 60% 补全评测；
- `test`：数据集本身只提供前 240 个 token，模型生成剩余 160 个 token。

## 获取方式

starter 中已经写好：

```python
from datasets import load_dataset

pokemon_dataset = load_dataset("lca0503/ml2025-hw4-pokemon")
colormap = list(load_dataset("lca0503/ml2025-hw4-colormap")["train"]["color"])
```

第一次运行会下载数据并缓存到 Hugging Face 的本地缓存目录（Windows 通常为 `C:\Users\<用户名>\.cache\huggingface\datasets`）。数据量很小，不需要手动下载。

Hugging Face 可能提示：

```text
You are sending unauthenticated requests to the HF Hub...
```

这是公开数据集的匿名访问提示，不是报错。

## 数据集不随仓库提交

为了避免仓库体积过大，本仓库不提交原始数据；只提交数据来源、处理方式和复现结果。若需要离线运行，可以先把以上两个数据集下载到本地，再修改 `load_dataset` 的路径或使用本地缓存。
