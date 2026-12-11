# 面向资源受限场景的轻量类增量学习

Python 程序设计与实现课程期末项目。研究在固定小内存、无预训练的小骨干条件下，用轻量样本回放、类原型与原型感知的 logit 校准缓解类增量学习中的灾难性遗忘。

## 当前状态

- [x] 选题报告
- [x] 数据划分与数据管线（pytest 通过）
- [x] Fine-tuning / Experience Replay 基线（Split-MNIST 冒烟测试通过）
- [ ] EWC / LwF / DER++ 基线
- [ ] 原型感知的 logit 校准
- [ ] 主实验、消融与结果分析
- [ ] 论文与最终打包

## 环境

- Python 3.12.9
- PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128
- CUDA 可用：NVIDIA GeForce RTX 4050 Laptop GPU（6 GB）
- 其余依赖及精确版本见 `requirements.txt`

## 数据集

- Split-MNIST、Split-FashionMNIST：官方 60k/10k 划分，按类别切成 5 个任务，每任务 2 类。
- Split-CIFAR-10：官方 50k/10k 划分，按类别切成 5 个任务，每任务 2 类。

数据集由 `torchvision` 自动下载，不提交到仓库。划分脚本与随机种子将记录在 `src/cllearn/data.py`。

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps

# 冒烟测试：Split-MNIST 前两个任务，各 1 epoch
python train.py --config configs/split_mnist_finetune.yaml --epochs 1 --max-tasks 2
python train.py --config configs/split_mnist_er.yaml --epochs 1 --max-tasks 2

# 单元测试
pytest -q
```

完整实验默认跑 5 个任务；结果写入 `results/`，日志写入 `logs/`。

## 自动演示

录屏或现场演示使用：

```bash
python demo.py
```

脚本会逐条执行 `pytest`、Fine-tuning 和 Experience Replay，并在关键结果处停留。可用 `python demo.py --help` 查看 `--fast`、`--clean`、`--speed`、`--pause-scale` 等参数。

## 初步结果（Split-MNIST，5 任务，各 2 epochs，单种子）

| 方法 | ACC | BWT | Forgetting |
|---|---|---|---|
| Fine-tuning | 0.1018 | -0.9980 | 0.9980 |
| Experience Replay（缓冲 500） | 0.7177 | -0.3467 | 0.3467 |

## 目录结构

```text
project/
  configs/            # YAML 实验配置
  logs/               # 运行日志（保留用于复现）
  results/            # 指标 CSV 与图表
  src/cllearn/        # 数据、模型、缓冲、方法与指标
  tests/              # pytest 测试
  train.py            # 训练入口
  demo.py             # 自动演示脚本
  requirements.txt
  README.md
```

## 可复现性

- 随机种子：数据划分固定 42；模型训练使用 42 / 43 / 44。
- 任务顺序：固定顺序，所有方法共享。
- 主要超参数：SGD，lr=0.01，momentum=0.9，weight_decay=5e-4，batch_size=64，epochs=2；ER 缓冲上限 500，每类 50。
- 运行环境：Python 3.12.9，torch 2.11.0+cu128，torchvision 0.26.0+cu128。
