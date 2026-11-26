# Feature Distillation & Attention Transfer Results

All 15 formal experiments run for 200 epochs on CIFAR-100 (ResNet-34 -> ResNet-18, SGD lr=0.1, cosine schedule, batch size 128, seed 42).

## All Experiments

| Experiment ID | Method | Best Epoch | Test Top-1 (%) | Params (M) | FLOPs (G) |
|---|---|---:|---:|---:|---:|
| `fitnet_layer3-layer3_conv1x1_w0.1_s42` | FitNetSingleStage | 185 | 77.46 | 11.220 | 1.1109 |
| `fitnet_layer3-layer3_conv1x1_w1_s42` | FitNetSingleStage | 188 | 77.30 | 11.220 | 1.1109 |
| `fitnet_layer3-layer3_conv1x1_w10_s42` | FitNetSingleStage | 197 | 77.59 | 11.220 | 1.1109 |
| `at_layer3-layer3_none_w1_s42` | AT | 181 | 77.59 | 11.220 | 1.1109 |
| `at_layer3-layer3_none_w10_s42` | AT | 191 | 77.87 | 11.220 | 1.1109 |
| `at_layer3-layer3_none_w100_s42` | AT | 199 | 77.02 | 11.220 | 1.1109 |
| `fitnet_layer1-layer1_conv1x1_w0.1_s42` | FitNetSingleStage | 193 | 77.75 | 11.220 | 1.1109 |
| `fitnet_layer2-layer2_conv1x1_w0.1_s42` | FitNetSingleStage | 191 | 77.69 | 11.220 | 1.1109 |
| `fitnet_layer4-layer4_conv1x1_w0.1_s42` | FitNetSingleStage | 197 | 77.80 | 11.220 | 1.1109 |
| `at_layer1-layer1_none_w10_s42` | AT | 181 | 77.50 | 11.220 | 1.1109 |
| `at_layer2-layer2_none_w10_s42` | AT | 193 | 77.12 | 11.220 | 1.1109 |
| `at_layer4-layer4_none_w10_s42` | AT | 197 | 77.95 | 11.220 | 1.1109 |
| `at_layer2-layer2_layer3-layer3_layer4-layer4_none_w10_s42` | AT | 199 | 78.38 | 11.220 | 1.1109 |
| `fitnet_layer3-layer3_identity_w0.1_s42` | FitNetSingleStage | 197 | 77.47 | 11.220 | 1.1109 |
| `fitnet_layer2-layer3_conv1x1_w0.1_s42` | FitNetSingleStage | 185 | 77.76 | 11.220 | 1.1109 |

## Layer Selection, Projection, and Cross-Layer Ablations

Weights (`lambda`) are selected on the validation set using `layer3:layer3` (`FitNetSingleStage: 0.1`, `AT: 10`), then fixed across all ablations.

| Method | Layer Pairs | Projection | Lambda | Best Val Top-1 (%) | Test Top-1 (%) |
|---|---|---|---:|---:|---:|
| AT | `layer1:layer1` | none | 10 | 77.58 | 77.50 |
| AT | `layer2:layer2,layer3:layer3,layer4:layer4` | none | 10 | 78.32 | 78.38 |
| AT | `layer2:layer2` | none | 10 | 78.46 | 77.12 |
| AT | `layer3:layer3` | none | 10 | 77.90 | 77.87 |
| AT | `layer4:layer4` | none | 10 | 78.60 | 77.95 |
| FitNetSingleStage | `layer1:layer1` | conv1x1 | 0.1 | 78.02 | 77.75 |
| FitNetSingleStage | `layer2:layer2` | conv1x1 | 0.1 | 78.28 | 77.69 |
| FitNetSingleStage | `layer2:layer3` | conv1x1 | 0.1 | 77.60 | 77.76 |
| FitNetSingleStage | `layer3:layer3` | conv1x1 | 0.1 | 78.04 | 77.46 |
| FitNetSingleStage | `layer3:layer3` | identity | 0.1 | 77.68 | 77.47 |
| FitNetSingleStage | `layer4:layer4` | conv1x1 | 0.1 | 77.58 | 77.80 |

## Key Findings

- **Attention Transfer (AT)**: Multi-layer alignment (`layer2+layer3+layer4`, `lambda=10`) achieves the highest Test Top-1 accuracy of **78.38%**, outperforming every single-layer AT configuration (`layer1`: 77.50%, `layer2`: 77.12%, `layer3`: 77.87%, `layer4`: 77.95%).
- **Single-stage FitNet**: Deeper single-layer alignment (`layer4`: 77.80%) slightly outperforms middle-layer alignment (`layer3`: 77.46%) at `lambda=0.1`. On `layer3:layer3`, `identity` projection (77.47%) and bias-free `1x1 Conv` projection (77.46%) perform virtually identically.
- **Cross-layer FitNet**: Aligning `student.layer2 -> teacher.layer3` (spatial adaptive pooling + `1x1 Conv`) reaches **77.76%**, compared with `layer2:layer2` (77.69%) and `layer3:layer3` (77.46%).
- **Student Complexity**: Exported ResNet-18 student models contain **11.220M** parameters and **1.1109 GFLOPs** (pure student only; projection heads are discarded at inference).
