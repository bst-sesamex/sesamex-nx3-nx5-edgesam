[English](./README.md) | 简体中文

# EdgeSAM

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

**EdgeSAM**（Prompt-in-the-Loop Distilled Segment Anything，覆盖官方 **`edge_sam`** 与 **`edge_sam_3x`** 两个变体，`1024×1024` letterbox，支持**点提示 / 框提示**交互式零样本任意目标分割）的完整部署示例，包含三段式静态 ONNX 资产与 YAML 转换配置、预编译五件套模型包、Python（`pybsnn`）与 C++（`libbsnnrt`）三段式运行时以及板端实测性能与精度报告。

## 概述

- **任务**：提示式零样本图像分割（支持点提示与框提示）
- **论文**：*EdgeSAM: Prompt-In-the-Loop Distillation for On-Device Deployment of SAM* (https://arxiv.org/abs/2312.06660)
- **官方实现**：Chong Zhou et al. (S-Lab License 1.0) — https://github.com/chongzhou96/EdgeSAM
- **NX-5000-D016-M 三段式 NPU 架构**：
  - **Encoder Part 1（`*_encoder_part1`，NPU）**：RepViT Stem + Stage 1（`1024×1024` WHD UINT8 BGR 平面输入，片上 Prep 自动完成 BGR→RGB、均值减法 `[123.675, 116.28, 103.53]` 与精确 `2^-12` 缩放 `[0.01708984375, 0.017578125, 0.017333984375]`）-> `stage1_feat [1, 96, 128, 128]` DWH（`0.14 GB`）。
  - **CPU 桥接层 1→2**：轻量级 DWH 原位重排量化写入 Encoder Part 2 BSNN 输入缓冲区（仅 **`~1.63 ms`**）。
  - **Encoder Part 2（`*_encoder_part2`，NPU）**：RepViT Stages 2–4 + 多尺度特征融合 + Neck -> `image_embeddings [1, 256, 64, 64]` DWH（`0.09 GB`）。
  - **CPU Prompt Encoder + 桥接层 2→Dec**：使用 6 KB 权重文件（`*_prompt_weights.bin`）在 **`0.009 ms`** 内将任意点/框坐标编码为 `sparse_prompt_embeddings [1, 256, 1, 2]`，同时将 `image_embeddings` 量化打包为 WHD 送入解码器（`~2.82 ms`）。
  - **Mask Decoder（`*_decoder`，NPU）**：双向 Transformer + 4-Mask 超网络 -> `masks [1, 4, 256, 256]` 与 `iou_predictions [1, 4]`（`0.07 GB`），复用已编码图像特征时支持 **`~30.9 FPS`** 交互式连续重提示。
- **量化优化**：
  - 保留静态 Opset-17 标准 GELU 拓扑，使编码器 27 处与解码器 2 处 GELU 全部融合为 NPU 原生 `BstGelu`，零 DSP 回退。
  - 对 RepViT 残差分支分阶段应用 **SmoothQuant（`alpha = 0.85`）**，结合 Neck 通道衰减和 `percentile_0.999` 校准进行 INT8 量化。
  - 针对 NX-5000-D016-M 的 4096 维矩阵乘法，将解码器超网络等价改写为四维广播 `Mul + Conv2d(32, 1, k=1)`（`mask_cos = 1.000000`）。对自注意力的 Softmax 输入使用 `weight_perchannel`（`minmax`）校准，板端余弦相似度为 `0.9938–0.9940`。

## NPU 推理基准

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。多段模型按每个包独立测得的时延各计一次后求和，未计入段间处理和重复调用。此值不能代表完整任务吞吐量。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `edge_sam_3x` | 3 | 157.470 / 6.35 ([1](benchmarks/a1000/edge_sam_3x_encoder_part1-a1000/performance.md) [2](benchmarks/a1000/edge_sam_3x_encoder_part2-a1000/performance.md) [3](benchmarks/a1000/edge_sam_3x_decoder-a1000/performance.md)) | 70.605 / 14.16 ([1](benchmarks/c1200/edge_sam_3x_encoder_part1-c1200/performance.md) [2](benchmarks/c1200/edge_sam_3x_encoder_part2-c1200/performance.md) [3](benchmarks/c1200/edge_sam_3x_decoder-c1200/performance.md)) |
| `edge_sam` | 3 | 157.420 / 6.35 ([1](benchmarks/a1000/edge_sam_encoder_part1-a1000/performance.md) [2](benchmarks/a1000/edge_sam_encoder_part2-a1000/performance.md) [3](benchmarks/a1000/edge_sam_decoder-a1000/performance.md)) | 70.642 / 14.16 ([1](benchmarks/c1200/edge_sam_encoder_part1-c1200/performance.md) [2](benchmarks/c1200/edge_sam_encoder_part2-c1200/performance.md) [3](benchmarks/c1200/edge_sam_decoder-c1200/performance.md)) |

数字链接为逐包报告。详见 [测试环境和复测命令](./evaluator/README_cn.md)。

以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原 C++ 示例计入输入与输出内存同步。

## 支持模型（Aura C1200，`1024×1024`）

| 模型 | 浮点 Box mIoU | NX-5000-D016-M INT8 Box mIoU | Box IoU@0.5 | 浮点 / INT8 Point mIoU | C++ 端到端 FPS | 总内存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `edge_sam` *(默认)* | 79.86% | **78.36%** (`-1.50%`) | **93.64%** | 51.23% / **49.77%** | **12.19** (82.01 ms) | 0.30 GB |
| `edge_sam_3x` | 79.51% | **78.00%** (`-1.51%`) | **91.62%** | 53.24% / **49.93%** | **12.20** (81.96 ms) | 0.30 GB |

COCO 精度在 **100 张严格独立留出的 COCO `val2017` 图像**（346 个实例，与 100 张校准集无重叠）上实测；C++ 耗时为 NX-5000-D016-M 板端预热后的单调时钟中位数（`libbsnnrt.so.0.13.0`，`truck.jpg` `1800×1200`，`-w 5 -n 20`）。

## 支持模型（Kalos A1000，`1024×1024`，板端实测验证）

| 模型 | 浮点 Box mIoU | NX-3000-D008-M 板端 Box mIoU (`stab`) | Box IoU@0.5 | NX-3000-D008-M Box Dice | C++ 端到端 FPS | 总内存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `edge_sam` *(默认)* | 79.86% | **67.17%**（Oracle `69.87%`） | **81.84%** | **78.27%** | **4.77** (209.51 ms) | 0.23 GB |
| `edge_sam_3x` | 79.51% | **70.90%**（Oracle `73.36%`） | **86.46%** | **81.18%** | **4.73** (211.55 ms) | 0.23 GB |

> [!NOTE]
> 在 NX-3000-D008-M 上，编译器会将 `dim=4096` 的交叉注意力 Softmax 拆分为 4×1024 的 `ExpEdp + Div`。NX-3000-D008-M 解码器在 3 处 `dim=4096` Softmax 前插入数学等价的 `ReduceMax -> Sub -> Clip(-12, 0)` 进行归一化，并采用 `Gather` 实现切片，配合 `enable_dsp_custom: false` 与 `memory_auto_management: true` 编译。两个解码器在板端 C++ 与 PyBSNN 输出完全一致（`edge_sam_3x` 在 100 张独立 COCO 图像上实测 Box mIoU **`70.90%`**、IoU@50 **`86.46%`**）。

## 目录结构

```text
.
├── conversion/                   # 6 份 NX-5000-D016-M + 6 份 NX-3000-D008-M YAML 配置与三段式静态 ONNX 模型资产
├── evaluator/                    # NX-5000-D016-M 与 NX-3000-D008-M 完整性能测试与 100 图浮点 vs 量化 COCO 评测报告
├── model/                        # 预编译 NX-5000-D016-M（c1200/）与 NX-3000-D008-M（a1000/）五件套模型包 + 提示编码权重
├── runtime/python/               # PyBSNN 三段式 Python 示例（自动识别 NX-5000-D016-M / NX-3000-D008-M）
├── runtime/cpp/                  # C++ 三段式源码、build.sh [c1200|a1000]、run_demo.sh 与内置 usr/ SDK
├── runtime/prebuild/             # 交叉编译好的 AArch64 可执行文件（edgesam-c1200、edgesam-a1000）
└── test_data/                    # 测试图像（truck.jpg）与板端框/点提示分割可视化结果
```

## 快速开始

将完整仓库复制到目标板并保留目录结构和执行权限。NX-3000-D008-M 使用 `a1000`，NX-5000-D016-M 使用 `c1200`。板端需安装 libbsnnrt 0.13.0。Python 示例还需要与系统镜像匹配的 PyBSNN、NumPy 和 OpenCV。以下命令在板端仓库根目录分别执行，任选所需示例。

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py)
(cd runtime/python && python3 pybsnn_demo.py edge_sam_3x)
(cd runtime/python && python3 pybsnn_demo.py --point 500,375)
(cd runtime/python && python3 pybsnn_demo.py --all)
```

### C++

使用随附的预编译程序即可跳过编译。启动脚本根据板卡选择模型。

```bash
(cd runtime/cpp && bash run_demo.sh)
(cd runtime/cpp && bash run_demo.sh edge_sam_3x)
(cd runtime/cpp && bash run_demo.sh --point)
(cd runtime/cpp && bash run_demo.sh --all)
```

### 可选的主机交叉编译

在目标板配套的 SDK 容器内，从仓库根目录选择对应平台的一条命令。

```bash
# NX-5000-D016-M
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
# NX-3000-D008-M
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

将生成的 `runtime/prebuild/` 中对应平台的程序随仓库部署到板端，保留 `model/`、`test_data/` 和运行时依赖，再执行上面的 C++ 示例。

## 板端推理效果

| 框提示（`75,275,1725,850`） | 点提示（`500,375`） |
| :---: | :---: |
| ![box](./test_data/edge_sam_truck_box.jpg) | ![point](./test_data/edge_sam_truck_point.jpg) |

## 评测报告

完整的 `bsnn_sample_internal` 测速、C++ `libbsnnrt` 分阶段耗时、PyBSNN 一致性校验与 100 图浮点 vs. 量化 COCO 精度对比见 [`evaluator/README_cn.md`](./evaluator/README_cn.md)。
