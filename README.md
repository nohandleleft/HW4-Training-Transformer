# HW4 Training Transformer：小 GPT-2 像素序列补全

> 本科科研训练 · 阶段二项目复现  
> 题目：李宏毅 ML2025 Spring HW4 **Training Transformer**（ML2026 Spring 同题）  
> 实现方式：从官方 starter 出发，在本地 RTX 5060 Ti 8GB 上从零训练一个小型 decoder-only GPT-2，完成 20×20 宝可梦图像的前 60% → 后 40% 自回归补全。

![Generated test samples](results/output.png)

**快速入口：** [复现代码](code/hw4_training_transformer.ipynb) · [任务理解](notes/01-任务理解.md) · [AI 对话记录](docs/ai_conversation.md) · [原始作业 PDF](course-materials/ML2025-Spring-HW4.pdf) · [训练/验证曲线](results/loss_curve.png) · [生成样例](results/output.png)

## 结果速览

| 项目 | 结果 |
| --- | --- |
| 任务 | 输入前 240 个像素 token，生成后 160 个 token，还原为 20×20 RGB 图 |
| 模型 | GPT-2 架构，2 层、2 头、64 维，词表 167，上下文长度 400 |
| 参数量 | 136,384 |
| 数据 | 792 张 20×20 图：train 632 / dev 80 / test 80 |
| 训练配置 | epochs=50，lr=1e-3，batch=16，AdamW(weight_decay=0.1)，seed=0 |
| 最佳验证 loss | **1.4965**（epoch 50，按验证集 loss 选择） |
| 对应训练 loss | 1.4755 |
| 对应 reconstruction accuracy | 0.3198 |
| 官方 FID / PDR | 未在本地计算（需要 JudgeBoi 与官方分类器），见“局限与后续” |

- 训练/验证损失曲线与 accuracy 曲线见 `results/loss_curve.png`、`results/accuracy_curve.png`。
- 最终权重见 `results/best_model.pth`；测试集 80 张图的生成结果见 `results/output.png` 和 `results/reconstructed_results.txt`。
- 验证集 reconstruction accuracy 波动较大，只作为辅助观察；checkpoint 按 **validation loss** 选择。
- 生成任务是“补全一个合理的延续”，不是逐像素复现测试图；官方评分也不是像素准确率。

## 任务与数据

- 每张图 20×20 = 400 个像素；每个像素的颜色编号是一个 token，共 167 种颜色。
- 训练时用 `sequence[:-1]` 预测 `sequence[1:]`，目标是 next-token prediction。
- 验证时输入前 240 个 token，预测后 160 个 token。
- 测试集在数据集中只提供前 240 个 token；模型自回归生成到 400 个 token 后，通过 colormap 还原成 RGB 图片。
- 数据来源：[lca0503/ml2025-hw4-pokemon](https://huggingface.co/datasets/lca0503/ml2025-hw4-pokemon)、[lca0503/ml2025-hw4-colormap](https://huggingface.co/datasets/lca0503/ml2025-hw4-colormap)。仓库不直接提交数据，细节见 [`data/README.md`](data/README.md)。

## 方法与实现

- 模型：`GPT2Config` + `AutoModelForCausalLM.from_config(config)`，随机初始化、从头训练，**不加载预训练 GPT-2 权重**。
- 配置：`n_layer=2`、`n_head=2`、`n_embd=64`、`vocab_size=167`、`n_positions=400`，dropout 0.1。
- 训练：`CrossEntropyLoss`，`AdamW(lr=1e-3, weight_decay=0.1)`，每轮记录 train loss、validation loss 和验证集 reconstruction accuracy，按最低 validation loss 保存 best checkpoint。
- 推理：对测试集的 240-token 前缀调用 `model.generate(..., max_length=400)`，取生成的 400 个 token，映射回 RGB。
- 评估限制：没有 NTU 课程账号，未向 JudgeBoi 提交；本地主要使用 validation loss、reconstruction accuracy 和生成样例。官方 FID/PDR 与 simple baseline 阈值未验证。

## 训练结果

![Train / Val Loss](results/loss_curve.png)

![Reconstruction Accuracy](results/accuracy_curve.png)

观察：

- Train loss 与 validation loss 都在下降，最后阶段趋于平台；没有出现“train loss 下降、val loss 明显上升”的过拟合现象。
- 最终按 validation loss 选出的模型在 epoch 50：val loss 1.4965，train loss 1.4755。
- reconstruction accuracy 有噪声（80 张验证图，且是生成后逐 token 匹配），不用于 checkpoint 选择。
- 生成样例在轮廓和配色上已经呈现宝可梦特征，但细节、颜色块和局部结构仍不稳定；这与 632 张训练图、136K 参数和简单的训练预算相符。

## 复现

### 环境

本项目在以下环境完成：

- Windows 11
- Python 3.13.9
- torch 2.14.1+cu130
- transformers 5.27.1
- datasets 3.3.2
- numpy 2.5.5 / matplotlib 3.11.2 / pillow 13.0.0 / tqdm 4.70.2
- GPU：NVIDIA GeForce RTX 5060 Ti 8GB

### 安装

```bash
git clone https://github.com/nohandleleft/HW4-Training-Transformer.git
cd HW4-Training-Transformer

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

如果只想用 CPU 运行，可把 `requirements.txt` 中的 `torch` 换成 CPU 版；本项目使用 GPU 训练。

### 运行

用 VS Code / Jupyter 打开：

```text
code/hw4_training_transformer.ipynb
```

首次运行会在 Hugging Face 下载数据并缓存到本地。notebook 顶部的 `%pip install` cell 在环境已经装好后可以跳过。

- 训练：按顺序运行数据、模型、训练 cell；训练会把 best checkpoint 保存到 `checkpoints_curve/`。
- 已有权重推理：如果不想重新训练，可先：

```bash
mkdir checkpoints_curve
copy results\best_model.pth checkpoints_curve\best_model.pth
```

然后运行 notebook 中的 **Inference** 部分即可（仍然需要先运行 imports、数据加载和模型配置）。

> 注意：`matplotlib.use("Agg")` 是 notebook 中为了保存图片设置的；若想在 notebook 里直接看图，运行 `%matplotlib inline` 或删除该行。

## 目录结构

```text
HW4-Training-Transformer/
├─ README.md
├─ requirements.txt
├─ code/
│  └─ hw4_training_transformer.ipynb      # 复现代码（starter + 本地修改）
├─ notes/
│  └─ 01-任务理解.md                       # 运行前写下的任务理解与疑问
├─ docs/
│  └─ ai_conversation.md                  # AI 交互记录（提示词 + 关键输出 + 我的处理）
├─ course-materials/
│  └─ ML2025-Spring-HW4.pdf               # 原始作业说明
├─ data/
│  └─ README.md                           # 数据来源、格式、划分
└─ results/
   ├─ best_model.pth                      # 按 val loss 选出的权重（epoch 50）
   ├─ loss_curve.png
   ├─ accuracy_curve.png
   ├─ output.png                          # 测试集生成样例
   └─ reconstructed_results.txt           # 80 张测试图的 400-token 序列
```

## AI 使用说明

本项目的 AI 交互记录见 [`docs/ai_conversation.md`](docs/ai_conversation.md)。

- 项目主体代码来自课程官方 starter；我没有把整份 PDF / starter 交给 AI 让它生成完整项目。
- AI 主要用于：解释概念、排查环境与代码错误、提出局部修改建议（如验证集 loss 的序列拼接、训练历史记录、绘图和 Matplotlib 后端问题）、复盘训练结果。
- 任务理解初稿由我写，AI 帮助纠正概念错误和补全结构，最终内容由我确认；训练运行和结果核对由我完成，所有关键修改都实际运行验证过。
- 原始 DeepSeek Harness 会话是本地会话，没有可公开分享的网页链接，因此按实验室要求把提示词、关键 AI 输出和处理过程整理成仓库内的 markdown 文件；这个文件的 GitHub 链接就是对话记录入口。

## 局限与后续

- 未在 JudgeBoi 上提交，未计算官方 FID/PDR；无法确认是否达到官方 simple baseline 阈值（2025 版 simple baseline 要求 FID≤84.5、PDR≥0.1）。
- 只做了默认配置的 simple baseline，没有完成不同模型 config、不同 epoch/lr 的严格对照。
- 只使用一个随机种子；reconstruction accuracy 只是代理指标，不是官方生成质量指标。
- 后续可以：增加 validation 监控和早停；对比 `n_embd=128` 等配置；接入官方评估；补充多 seed 结果。

## 参考

- 实验室培养方案：<https://github.com/STAIR-BUPT/Basic-Research-Training>
- 课程主页：[ML 2026 Spring](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php)、[ML 2025 Spring](https://speech.ee.ntu.edu.tw/~hylee/ml/2025-spring.php)
- 作业说明：[ML2025-Spring-HW4.pdf](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2025-course-data/hw4.pdf)
- 数据：[ml2025-hw4-pokemon](https://huggingface.co/datasets/lca0503/ml2025-hw4-pokemon)、[ml2025-hw4-colormap](https://huggingface.co/datasets/lca0503/ml2025-hw4-colormap)
- 参考交付格式：[fyh20070930/covid-regression](https://github.com/fyh20070930/covid-regression)、[LeoBeck1225/dl-food-classification](https://github.com/LeoBeck1225/dl-food-classification)、[tongle-lab/ml2022-hw2-phoneme-classification](https://github.com/tongle-lab/ml2022-hw2-phoneme-classification)
