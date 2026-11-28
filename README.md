# 基于视觉 Transformer 的服饰分类与图像块筛选

最终模型使用卷积前端和两层 Transformer，完整输入为 Fashion-MNIST 图像的全部 49 个空间位置。最佳权重取自第 26 轮，验证集判对 5,365 / 6,000 张（89.42%），官方测试集判对 8,884 / 10,000 张（88.84%），测试宏平均 F1 为 0.8883。单图端到端延迟中位数为 0.606 毫秒，使用本机四线程 CPU，预热 30 次后测量 300 张图。[测试汇总](results/summary.csv) · [相对初版的修改说明](修改说明.md)

## 结果文件

最终训练和评测文件集中在 `results/`，可直接查看三张图。

| 图片 | 内容 |
|---|---|
| [训练曲线](results/training.png) | 30 轮的训练损失和完整图验证准确率 |
| [混淆矩阵](results/confusion.png) | 官方完整测试集的真实类别（行）与预测类别（列） |
| [选块示例](results/example.png) | 同一张测试图在完整、随机、中央及两档能量选块条件下的预测，蓝色标记移除区域。此图仅对该样本演示选块效果 |

[最佳权重](results/best.ckpt)、[训练配置](results/config.json)、[最佳轮次](results/best.json)、`split.npz` 和 [训练历史](results/history.csv) 用于复现训练。验证记录见 `validation.csv`、`validation_predictions.npz`。正式测试评估完整输入，逐样本预测及混淆矩阵在 `predictions.npz`、`confusion.npz`，分类指标见 `per_class.csv`、`test_runs.csv` 和 `summary.csv`，计时明细及环境见 `latency.csv` 和 `benchmark.json`。

## 完整图实验对照

各组使用相同的 54,000 张训练图和 6,000 张验证图，表中训练种子为 42。每轮按完整图验证准确率保存权重。

| 实验 | 训练配置 | 最佳轮次 | 验证正确数 / 6,000 | 验证准确率 |
|---|---|---:|---:|---:|
| 1 · 训练数据 | 原 ViT，15 轮 | 15 | 5,285 | 88.08% |
| 2 · 平移 | 每图水平、垂直独立平移最多 2 像素，零填充 | 15 | 5,148 | 85.80% |
| 2 · 翻转 | 每图以 50% 概率水平翻转 | 15 | 5,236 | 87.27% |
| 3 · 训练时长 | 原 ViT，无增强，固定学习率，30 轮 | 26 | 5,300 | 88.33% |
| 3 · 学习率 | 同为 30 轮，前 2 轮线性预热，随后余弦衰减至 0.000003 | 27 | 5,325 | 88.75% |
| 4 · 卷积前端 | 沿用上组配置，将线性图块投影替换为两层卷积 | 26 | 5,365 | **89.42%** |

固定划分、改用训练种子 43 后，入选配置从头训练的最佳验证准确率为 89.35%。正式结果采用预先选定的种子 42 权重。

## 复现

项目使用 Python 3.9 和 MindSpore 2.6。以下命令从项目根目录执行，解释器位于上级目录的虚拟环境。其他机器可在兼容环境中安装 `requirements.txt`。

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
../.venv/bin/python evaluate.py --source results --full-only
```

从头训练最终配置可使用以下命令。

```sh
../.venv/bin/python train.py --per-class 5400 --rates 0.0003 --epochs 30 \
  --stem conv --schedule cosine --seed 42 --split-seed 42
```

新训练和对 `results/` 的复测默认写入 `experiments/` 下的时间戳目录。用 `--source` 可以复测其他训练目录，用 `--grid` 可以评估多种选块策略。初版代码与当时的结果可通过 Git 标签 `v1` 查阅。
