# AI 交互记录：HW4 Training Transformer

> 记录时间：2026-12-20 至 2026-12-26  
> 项目：李宏毅 ML2025 / ML2026 Spring HW4《Training Transformer》复现  
> AI 工具：DeepSeek Harness（deepseek-flash）  
> 记录人：李奕澎（GitHub: nohandleleft）

## 说明

这是本项目与 AI 的交互归档。原始 DeepSeek Harness 会话是本地会话，没有可公开访问的分享链接，因此把**提示词、关键 AI 输出和我的处理过程**整理进仓库。这个文件的 GitHub 页面就是对话记录入口。

> 说明：下面的“我的提示词”为原文或节选；“AI 输出（节选）”是关键内容的整理，部分为原文摘录，不是逐字全文。完整原始会话保存在本地 Harness 中；本文件按实验室要求保留与项目推进相关的提示词、AI 输出和处理结果。

我使用 AI 的方式是：

- 让 AI 解释概念、排查环境和代码报错、审查局部修改方案；
- 项目主体代码来自课程官方 starter，在此基础上根据实际情况修改；
- 任务理解初稿由我写，AI 帮助纠正概念错误、补全结构，最终由我确认；代码运行、结果核对、最终取舍由我完成；AI 给出的修改建议都经过实际运行验证；

## 最终结果

| 项目 | 结果 |
| --- | --- |
| 任务 | 给前 240 个像素 token，自回归生成后 160 个 token |
| 模型 | GPT-2 架构，2 层 / 2 头 / 64 维，词表 167，参数量 136,384 |
| 数据 | 792 张 20×20 图：train 632 / dev 80 / test 80 |
| 配置 | epochs=50，lr=1e-3，batch=16，AdamW(weight_decay=0.1)，seed=0 |
| 最佳 validation loss | 1.4965（epoch 50，按 validation loss 选择） |
| 对应 train loss | 1.4755 |
| 对应 reconstruction accuracy | 0.3198 |

官方 FID/PDR 没有在本地计算；这个仓库是 simple baseline 的复现，不是对官方 leaderboard 的提交。最终权重、曲线和生成样例见 `results/`。

---

## 1. 选题：从“课程太长”到“只复现一个项目”

### 我的提示词

> 这是我的本科科研任务，目前做到了阶段二，我的 ddl 是 1 月 4 日。目前主要问题是资源链接的课程时间太长，验收和期末考试时间撞车，一个一个学习肯定没有时间，有没有什么好办法，在可控时间内完成既定目标，同时大模型基础学习比较扎实？

### AI 输出（节选）

> 先给结论：**不要按“把课学完”来规划，按验收产出倒推。** 培养方案原文只要求“从入门课程中选取一个感兴趣的项目，借助 Coding Agent 完成项目复现”，验收单位是一个项目，不是课程进度。
>
> 推荐：李宏毅 ML2025/2026 HW4《Training Transformer》……官方 simple baseline 估计 T4 约 10 分钟，默认 2 层/2 头/64 维；你本机 8GB 显卡完全够。
>
> 目标只做 simple baseline，不要追 medium/strong。

### 我的处理

我接受了 HW4 作为阶段二项目，并按“先跑通 simple baseline，再决定是否做最小对照”的范围推进。最初也考虑过 ML2022 的 COVID 回归、Food-11 等参考仓库对应的作业，但它们的题目和“大模型基础”目标不一致，最后没有采用。

---

## 2. 资料溯源：HW4 具体从哪里来

### 我的提示词

> 你说的这个 HW4 原始链接从哪里找的，是实验室 github 链接下面的吗？

### AI 输出（节选）

> 不是实验室仓库里直接给的，是顺着实验室 README 的第二门课找过去的。
>
> 1. 实验室 README 阶段二只列了三门入口课……它没有直接放 HW4 链接。
> 2. 第二门课（B 站 `BV1o3wvzUEDD`）的播放列表里有“作业 (Training Transformer)”。
> 3. 按课程名找到李宏毅老师的官方课程页，Homework 表格中的 HW4 就是 Training Transformer，旁边有 PDF、Colab、Kaggle 链接。
>
> 2025 和 2026 的 HW4 是同一个任务；2026 版的 PDF 里也写了 “Slide Credit: ML2025 spring HW4”。

### 我的处理

我核对了实验室 README、课程页和 HW4 PDF。最终使用：

- 作业说明：`ML2025-Spring-HW4.pdf`
- starter：ML2026 Spring HW4 的 Kaggle notebook（与 2025 同题）

---

## 3. 零基础学习路径

### 我的提示词

> 好吧，现在还有一个问题，就是……我还是没有搞明白，具体可以调用什么……现在主要问题是我一窍不通，应该从哪里开始学习？

### AI 输出（节选）

> 别慌。这个作业对零基础确实有台阶，但它不是让你从零造 ChatGPT。官方 starter 已经把模型和训练循环写好了；你要补的是“读懂它”的最小知识。
>
> 你只需要 4 个概念：
> 1. Tensor：多维数组，PyTorch 版的 NumPy；
> 2. 训练循环：forward → loss → backward → step；
> 3. 模型：embedding / linear / attention / softmax / cross-entropy；
> 4. 自回归：看前面的 token 预测下一个。
>
> 学习路线：PyTorch 60 分钟教程 → 3Blue1Brown 的 GPT / Attention 视频或李宏毅 Transformer 架构课 → HW4 的 starter。不要先看完 54 小时的 ML2022 全集。

### 我的处理

我没有从零实现 Transformer；我先理解 starter 里的数据、模型、训练循环和生成逻辑，再运行 simple baseline。这个选择也符合作业“使用 sample code”的要求。

---

## 4. 平台选择：Colab、Kaggle 还是本地

### 我的提示词

> 国内 colab 访问需要挂梯子，所以如果一定要从 colab 和 kaggle 里面选的话只能用 kaggle，而 ml2025 提供 kaggle 代码的作业比较有限……

### AI 输出（节选）

> 不用因为 2025 的 Kaggle 少就换题，因为 2026 的同名 HW4 有 Kaggle 版，而且和 2025 是同一个任务。
>
> 另外，你不一定非要在 Kaggle 上跑：打开 notebook 后可以把代码复制/下载到本地，用你的 RTX 5060 Ti 跑。HW4 的小 GPT-2 8GB 完全够，训练约 10–30 分钟。

### 我的处理

我尝试注册 Kaggle，但因 Google reCAPTCHA 在国内加载不出来，账号验证/GPU 解锁遇到问题。最后改在本地 Windows + RTX 5060 Ti 上运行。本地不需要下载预训练模型，只需要数据和 Python 库；模型的初始权重由 `GPT2Config` 随机初始化。

---

## 5. 本地环境与第一次跑通

### 我的提示词

> 本地运行 pip install 需要装什么？

### AI 输出（节选）

> 主要装：
>
> - `torch`：用 `cu130` 的 CUDA 版，别直接 `pip install torch` 装成 CPU 版；
> - `transformers`；
> - `datasets==3.3.2`；
> - `numpy`、`matplotlib`、`pillow`、`tqdm`；
> - `ipykernel`。
>
> 你截图里停在了 Select Kernel；装好后要选 Python 3.13.9，再运行 notebook。

### 实际结果

- 环境：Windows 11、Python 3.13.9、RTX 5060 Ti 8GB。
- 安装：`torch 2.14.1+cu130`、`transformers 5.27.1`、`datasets 3.3.2` 等。
- 验证：`torch.cuda.is_available() == True`，设备为 `NVIDIA GeForce RTX 5060 Ti`。

### 这次遇到的环境问题

1. **`!pip install` 报 `'pip' 不是内部或外部命令`**
   - 原因：Windows 的 Scripts 目录不在 PATH。
   - 处理：改用 `%pip install ...` 或 `python -m pip install ...`，安装到当前 kernel 对应的 Python。

2. **`set_seed` 报 `NameError`**
   - 原因：重启 kernel 后没有重新运行 Import Packages cell；`set_seed` 是从 `transformers` 导入的。
   - 处理：按 Import Packages → Check Devices → Set Random Seed 的顺序重新运行。

3. **`NameError: name 'List' is not defined`**
   - 原因：`pixel_to_image` / `show_images` 的类型注解用了 `List`，但当前 kernel 没有导入。
   - 处理：在导入 cell 中加 `from typing import List, Tuple, Union`。

4. **复制 notebook 后 `NameError: name 'pokemon_dataset' is not defined`**
   - 原因：复制 notebook 只复制代码和输出，不复制原 kernel 中的 Python 变量；新副本跳过了数据加载 cell。
   - 处理：运行 “Load the pokemon dataset from Hugging Face Hub” cell，数据集走本地 Hugging Face 缓存，不重新下载。

5. **`FigureCanvasAgg is non-interactive, and thus cannot be shown`**
   - 原因：notebook 中为了保存图片调用了 `matplotlib.use("Agg")`，后端变成非交互式，`plt.show()` 只警告不显示。
   - 处理：在绘图前运行 `%matplotlib inline`，或者移除 `matplotlib.use("Agg")`；图片同时用 `plt.savefig` 保存到 `results/`。

---

## 6. 训练结果与指标讨论

### 第一轮默认训练

我第一次按官方 starter 跑完 50 epoch 后，得到一组默认参数的生成样例。损失大致从 1.52 降到 1.47，validation reconstruction accuracy 在 0.32 左右波动；生成图片已经能看出宝可梦轮廓和配色，但细节不稳定。

我当时以为“图像预测不准确”，AI 的解释是：

> 这是生成任务，不是逐像素重建。给前 60%，剩下的 40% 没有唯一正确答案；官方看 FID/PDR，不看像素准确率。默认模型只有 2 层、64 维，作为 simple baseline，这个结果不算失败。

### 关于“疑似过拟合”

我观察到后几轮 train loss 降低但 accuracy 没有明显提升，AI 建议：

> 仅凭 train loss 和 reconstruction accuracy 还不能断定过拟合。validation accuracy 是生成 160 个 token 后逐 token 匹配，80 张验证集波动大；需要 validation loss。
>
> 如果 train loss 继续下降、val loss 上升，才是过拟合；如果 val loss 也下降，更可能是还没训练够或指标噪声。

### 增加 validation loss 后的结果

我在训练循环里加入了 teacher-forced validation loss，按 validation loss 保存 best checkpoint，并在 `checkpoints_curve/` 重新跑了一轮。最终结果：

- best validation loss：1.4965（epoch 50）
- 对应 train loss：1.4755
- 对应 reconstruction accuracy：0.3198
- 生成样例：`results/output.png`

从这个结果看，val loss 和 train loss 都在下降，最后趋于平台；没有出现明显过拟合。accuracy 仍然噪声较大，不作为选模依据。

### 我遇到的最关键的 bug：validation loss 形状不匹配

我第一版 val loss 代码报：

```text
[WARN] shape mismatch: outputs_flat=torch.Size([3840, 167]), labels_flat=torch.Size([2560]), skip val loss for this batch
```

原因：dev 集返回 `inputs` 为前 240 个 token、`labels` 为后 160 个 token。`model(inputs)` 只有 240 个位置，直接和 160 个 labels 对比，形状对不上。AI 给的修复思路是：

> 把 `inputs` 和 `labels` 拼成完整的 400 个 token；输入 `full_ids[:, :-1]`（399 个），只取最后 160 个位置的 logits 和 `labels` 计算交叉熵。

我改成完整序列 teacher forcing 后，val loss 变成有限值，best checkpoint 才能正常保存。

### 关于旧模型/旧 checkpoint

我曾遇到“第一轮 train loss 只有 1.47，疑似用了旧模型”的问题。原因是：复制 notebook 文件不会重置 kernel；训练时用的仍是当前 kernel 中已经训练过的 `model`。AI 的检查建议是：

> 新模型第一次训练 loss 应接近 `ln(167) ≈ 5.12` 开始下降，不会一开始就是 1.47。要真正从头开始：Restart Kernel，重新执行 `set_seed(0)`、`model = AutoModelForCausalLM.from_config(config)`，并重建 optimizer。

我也确认了旧 baseline checkpoint 没有被覆盖：它的元数据是 `epoch=50`、`loss=1.4765`（旧的 train loss 选择逻辑），我把它备份为 `baseline_best_model.pth`。最终仓库使用的是带 validation loss 的新一轮结果（`checkpoints_curve`）。

---

## 7. 最终交付与 AI 使用边界

### 最终交付

- 代码：`code/hw4_training_transformer.ipynb`
- 任务理解：`notes/01-任务理解.md`
- 原始作业：`course-materials/ML2025-Spring-HW4.pdf`
- 结果：`results/best_model.pth`、`results/loss_curve.png`、`results/accuracy_curve.png`、`results/output.png`、`results/reconstructed_results.txt`
- 数据说明：`data/README.md`
- 环境：`requirements.txt`
- AI 记录：本文件

### AI 使用边界

- 我使用 AI 的方式是“解释 + 审查 + 查错 + 局部建议”，不是把整份 PDF 和 starter 丢给 AI 生成完整代码。
- 官方 starter 是课程提供的起点；我可以使用它，并需要能解释数据、模型、训练循环和生成过程。
- 我实际运行了 notebook，处理了环境、数据和代码问题，保存了曲线与生成结果；没有手改预测结果。
- 本文件保留了提示词和关键 AI 输出；截图中的个人账号信息没有进入仓库。

### 未完成与局限

- 没有 NTU 课程账号，未提交 JudgeBoi，因此没有官方 FID/PDR 分数；无法确认是否达到官方 simple baseline 阈值。
- 只完成默认 simple baseline，没有做完整的模型 config / lr / epoch 对照。
- 只使用一个随机种子；reconstruction accuracy 不是官方指标。
- 数据量只有 632 张训练图，模型只有 136K 参数；生成细节和颜色块仍不稳定。

## 8. 参考链接

- 实验室培养方案：<https://github.com/STAIR-BUPT/Basic-Research-Training>
- 课程主页：[ML 2026 Spring](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php)、[ML 2025 Spring](https://speech.ee.ntu.edu.tw/~hylee/ml/2025-spring.php)
- 作业说明：[ML2025-Spring-HW4.pdf](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2025-course-data/hw4.pdf)
- 数据：[ml2025-hw4-pokemon](https://huggingface.co/datasets/lca0503/ml2025-hw4-pokemon)、[ml2025-hw4-colormap](https://huggingface.co/datasets/lca0503/ml2025-hw4-colormap)
- 参考交付格式：[fyh20070930/covid-regression](https://github.com/fyh20070930/covid-regression)、[LeoBeck1225/dl-food-classification](https://github.com/LeoBeck1225/dl-food-classification)、[tongle-lab/ml2022-hw2-phoneme-classification](https://github.com/tongle-lab/ml2022-hw2-phoneme-classification)
