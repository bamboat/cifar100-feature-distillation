# CIFAR-100 中间特征蒸馏与注意力迁移（FitNets & Attention Transfer）

本项目独立实现并系统评测了面向 CIFAR-100（CIFAR ResNet-34 → CIFAR ResNet-18）的两种特征级知识蒸馏方法：

1. **单阶段 FitNets 风格特征对齐（`FitNetSingleStage`）**：将交叉熵损失与中间层特征 MSE 对齐损失联合优化，支持同层匹配、无偏置 `1×1 Conv` 投影、恒等映射（`identity`）及跨层空间/通道对齐。
2. **注意力迁移（`AT`, Attention Transfer）**：计算通道平方和空间注意力图并进行 L2 归一化，无需额外投影层即可支持单层与多层联合对齐。

仓库完全自包含，包含模型定义、数据划分、训练/断点续训、6+9 消融调度、复杂度评测、可视化脚本、单元测试，以及全部 15 组 200-epoch 正式实验的指标、配置、训练日志与图表。

---

## 目录结构

```text
cifar100-feature-distillation/
├── configs/
│   └── default.yaml              # 统一训练与蒸馏默认配置
├── src/
│   ├── models/cifar_resnet.py    # CIFAR 适配 ResNet-18 / ResNet-34（支持返回中间层特征）
│   ├── data/cifar100.py          # CIFAR-100 加载与确定性 45,000 / 5,000 划分
│   ├── losses/
│   │   ├── fitnet.py             # 单阶段 FitNets 特征 MSE 损失
│   │   └── attention_transfer.py # Attention Transfer 空间注意力损失
│   ├── modules/projection.py     # 自适应池化 + 1x1 Conv / Identity 投影与层对解析
│   ├── utils.py                  # 随机种子、IO、准确率、FLOPs、延迟等工具
│   ├── train.py                  # 独立训练入口（支持 fitnet / at / ce）
│   ├── run_experiments.py        # 6 次权重选择 + 9 次消融的自动调度器
│   ├── evaluate.py               # 纯学生模型参数量、FLOPs 与可选推理延迟评测
│   ├── visualize.py              # 特征对齐示意图与验证集注意力图可视化
│   └── summarize.py              # 结果汇总与消融柱状图生成
├── tests/                        # 单元测试（损失、梯度/冻结、断点续训、CLI 安全）
├── results/
│   ├── results.csv               # 15 组正式实验测试结果总表
│   └── experiments/              # 15 组实验的完整配置、日志、指标与权重 SHA256
├── figures/                      # 对齐示意图与消融结果图
├── reports/
│   └── results.md                # 实验结果与消融分析报告
├── requirements.txt
└── README.md
```

---

## 方法说明

### 1. 单阶段 FitNets 风格特征对齐（`FitNetSingleStage`）

$$\mathcal{L} = \mathcal{L}_{\text{CE}}(z_s, y) + \lambda_{\text{hint}} \cdot \text{MSE}\big(P(F_s),\, \text{sg}(F_t)\big)$$

- 特征取各残差 stage 最后一个 ReLU 后的输出（`layer1`–`layer4`）。
- 默认投影 $P$ 为无偏置 `1×1 Conv`（不加 BN/激活）；跨层匹配时先对学生特征做自适应平均池化对齐空间尺寸，再经 `1×1 Conv` 对齐通道；同层消融可切换 `identity`。
- 推理阶段丢弃投影层，仅导出纯 ResNet-18 学生权重。

### 2. 注意力迁移（`AT`）

$$A(F) = \sum_{c=1}^{C} F_c^2, \qquad a(F) = \frac{\text{flatten}(A(F))}{\max\big(\|\text{flatten}(A(F))\|_2,\, 10^{-6}\big)}$$

$$\mathcal{L}_{\text{AT}} = \frac{1}{N} \sum_{n=1}^{N} \big\|a(F_s^{(n)}) - a(\text{sg}(F_t^{(n)}))\big\|_2^2, \qquad \mathcal{L} = \mathcal{L}_{\text{CE}}(z_s, y) + \lambda_{\text{at}} \cdot \frac{1}{|S|} \sum_{(s,t)\in S} \mathcal{L}_{\text{AT}}^{(s,t)}$$

- 无需额外投影模块，直接支持单层或 `layer2+layer3+layer4` 多层联合对齐。

![特征对齐与注意力迁移示意图](figures/alignment.png)

---

## 15 组正式实验结果（CIFAR-100, 200 Epochs, Seed 42）

训练协议：CIFAR-100（45,000 训练 / 5,000 验证 / 10,000 测试），SGD（`lr=0.1`, `momentum=0.9`, `weight_decay=5e-4`），余弦退火 200 epoch，`batch_size=128`，按验证集 Top-1 选择最佳 checkpoint 并在测试集评测一次。

- 先在 `layer3:layer3` 上通过验证集选出权重：`FitNetSingleStage` 选定 $\lambda=0.1$，`AT` 选定 $\lambda=10$。
- 固定所选权重开展层选择（`layer1`–`layer4`）、AT 多层联合（`layer2+3+4`）、FitNet 投影消融（`identity` vs `conv1x1`）以及跨层匹配（`layer2 → layer3`）。

### 消融汇总（固定验证所选 $\lambda$）

| 方法 | 层对 | 投影 | $\lambda$ | 最佳验证 Top-1 (%) | 测试 Top-1 (%) |
|---|---|---|---:|---:|---:|
| `AT` | `layer2:layer2,layer3:layer3,layer4:layer4` | 无 | 10 | 78.32 | **78.38** |
| `AT` | `layer4:layer4` | 无 | 10 | 78.60 | 77.95 |
| `AT` | `layer3:layer3` | 无 | 10 | 77.90 | 77.87 |
| `AT` | `layer1:layer1` | 无 | 10 | 77.58 | 77.50 |
| `AT` | `layer2:layer2` | 无 | 10 | 78.46 | 77.12 |
| `FitNetSingleStage` | `layer4:layer4` | `conv1x1` | 0.1 | 77.58 | **77.80** |
| `FitNetSingleStage` | `layer2:layer3`（跨层） | `conv1x1` | 0.1 | 77.60 | 77.76 |
| `FitNetSingleStage` | `layer1:layer1` | `conv1x1` | 0.1 | 78.02 | 77.75 |
| `FitNetSingleStage` | `layer2:layer2` | `conv1x1` | 0.1 | 78.28 | 77.69 |
| `FitNetSingleStage` | `layer3:layer3` | `identity` | 0.1 | 77.68 | 77.47 |
| `FitNetSingleStage` | `layer3:layer3` | `conv1x1` | 0.1 | 78.04 | 77.46 |

完整 15 组结果（含全部权重候选 `FitNet: 0.1/1/10`、`AT: 1/10/100`）见 [`results/results.csv`](results/results.csv) 和 [`reports/results.md`](reports/results.md)。

纯学生 ResNet-18 复杂度：**11.220M** 参数量，**1.1109 GFLOPs**（推理阶段不包含教师与投影层）。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行单元测试与快速冒烟检查（CPU 可直接运行）

```bash
python -m unittest discover -s tests -v
python -m src.train --debug --epochs 1 --max-steps 2 --method fitnet --device cpu --run-tag smoke01
python -m src.train --debug --epochs 1 --max-steps 2 --method at --device cpu --run-tag smoke01
```

### 3. 从零训练教师模型与蒸馏学生（GPU 推荐）

仓库不包含大体积 `.pth` 模型权重和 CIFAR-100 原始数据集。可通过以下命令自行训练 ResNet-34 教师并复现全套实验（加 `--download` 可自动下载 CIFAR-100）：

```bash
# 1) 训练 ResNet-34 教师模型
python -m src.train --method ce --arch resnet34 --run-tag teacher01 --device cuda --download

# 2) 单次 FitNet 或 AT 蒸馏实验
python -m src.train --method fitnet --layer-pairs layer3:layer3 --projection conv1x1 --feature-weight 0.1 \
  --teacher-ckpt reproductions/teacher01/experiments/ce_resnet34_s42/checkpoints/weights.pth \
  --run-tag exp01 --device cuda

python -m src.train --method at --layer-pairs layer2:layer2,layer3:layer3,layer4:layer4 --feature-weight 10 \
  --teacher-ckpt reproductions/teacher01/experiments/ce_resnet34_s42/checkpoints/weights.pth \
  --run-tag exp01 --device cuda

# 3) 一键运行完整 6+9 实验矩阵（支持 --resume 断点续训）
python -m src.run_experiments --execute --run-tag rerun01 --device cuda \
  --teacher-ckpt reproductions/teacher01/experiments/ce_resnet34_s42/checkpoints/weights.pth
```

### 4. 汇总结果、评测复杂度与可视化

```bash
# 重新生成报告与消融图
python -m src.summarize

# 评测导出的纯学生权重复杂度（可选 --latency 测单样本延迟）
python -m src.evaluate --weights path/to/weights.pth --device cpu

# 生成机制示意图 SVG；传入模型权重可渲染验证集注意力热力图
python -m src.visualize
```
