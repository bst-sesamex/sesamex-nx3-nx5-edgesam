[English](./README.md) | 简体中文

# EdgeSAM 性能与精度评测报告（Aura C1200）

## NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。多段模型按每个包独立测得的时延各计一次后求和，未计入段间处理和重复调用。此值不能代表完整任务吞吐量。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `edge_sam_3x` | 3 | 157.470 / 6.35 ([1](../benchmarks/a1000/edge_sam_3x_encoder_part1-a1000/performance.md) [2](../benchmarks/a1000/edge_sam_3x_encoder_part2-a1000/performance.md) [3](../benchmarks/a1000/edge_sam_3x_decoder-a1000/performance.md)) | 70.605 / 14.16 ([1](../benchmarks/c1200/edge_sam_3x_encoder_part1-c1200/performance.md) [2](../benchmarks/c1200/edge_sam_3x_encoder_part2-c1200/performance.md) [3](../benchmarks/c1200/edge_sam_3x_decoder-c1200/performance.md)) |
| `edge_sam` | 3 | 157.420 / 6.35 ([1](../benchmarks/a1000/edge_sam_encoder_part1-a1000/performance.md) [2](../benchmarks/a1000/edge_sam_encoder_part2-a1000/performance.md) [3](../benchmarks/a1000/edge_sam_decoder-a1000/performance.md)) | 70.642 / 14.16 ([1](../benchmarks/c1200/edge_sam_encoder_part1-c1200/performance.md) [2](../benchmarks/c1200/edge_sam_encoder_part2-c1200/performance.md) [3](../benchmarks/c1200/edge_sam_decoder-c1200/performance.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
for pkg in model/"$CHIP"/*/; do
    [ -f "$pkg/weights.bin" ] || continue
    printf "%s\n" "$pkg"
    sh tools/benchmark.sh "$pkg" || break
done
```

> 以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原 C++ 示例计入输入与输出内存同步。

以下全部数据均在 **SesameX NX-5000-D016-M** 开发板（`libbsnnrt.so.0.13.0`、内核 `bstnpu-v0.2.3`、固件 `master-v8.0.0`、BSTNNX `8.3.1`）于 `1024×1024` letterbox 分辨率下实测获得。

## 1. 分段 `bsnn_sample_internal` 性能（全部 6 套模型包）

| 变体 | 模块 | 权重大小 | 总分配内存 | `bsnn_sample` FPS (默认) | `bsnn_sample` FPS (`-p 1`) |
|---|---|---:|---:|---:|---:|
| `edge_sam` | `encoder_part1` | 0.28 MB | 0.14 GB | **49.33** | **47.15** |
| `edge_sam` | `encoder_part2` | 5.67 MB | 0.09 GB | **55.94** | **54.87** |
| `edge_sam` | `decoder` | 12.43 MB | 0.07 GB | **31.10** | **30.38** |
| `edge_sam_3x` | `encoder_part1` | 0.28 MB | 0.14 GB | **49.33** | **47.03** |
| `edge_sam_3x` | `encoder_part2` | 5.67 MB | 0.09 GB | **55.91** | **54.70** |
| `edge_sam_3x` | `decoder` | 12.43 MB | 0.07 GB | **31.11** | **30.35** |

## 2. 端到端 C++（`edgesam-c1200`）与 Python（`pybsnn_demo.py`）板端性能

测试图像：`truck.jpg`（`1800×1200`），C++ 为预热 5 轮后 20 轮单调时钟中位数（`-w 5 -n 20`）。

| 变体与提示 | Prep (ms) | Enc1 (ms) | Bridge12 (ms) | Enc2 (ms) | Bridge2Dec + Prompt (ms) | Dec (ms) | Post (ms) | 总 NPU (ms / FPS) | C++ 端到端 (ms / FPS) | PyBSNN 端到端 (ms / FPS) | 最佳掩码 / 稳定性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `edge_sam`（框 `75,275,1725,850`） | 2.37 | 20.57 | 1.63 | 18.19 | 2.82 + 0.009 | 32.40 | 3.82 | **71.33 / 14.02** | **82.01 / 12.19** | 177.65 / 5.63 | `mask[0]` / `0.9686` |
| `edge_sam`（点 `500,375`） | — | — | — | — | — | — | — | **71.19 / 14.05** | **81.90 / 12.21** | — | `mask[2]` / `0.9580` |
| `edge_sam_3x`（框 `75,275,1725,850`） | 2.42 | 20.59 | 1.66 | 18.19 | 2.81 + 0.009 | 32.32 | 3.81 | **71.16 / 14.05** | **81.96 / 12.20** | 176.47 / 5.67 | `mask[0]` / `0.9691` |

- **交互式部署特性**：单张图像仅需执行一次图像编码（`Enc1 + Enc2`，**`38.76–38.78 ms` / `25.8 FPS` NPU**）；随后基于缓存 `image_embeddings` 的任意点/框连续重提示解码仅需 **`32.32–32.40 ms`（`30.9 FPS` NPU）**。
- **C++ 与 PyBSNN 数值一致**：两个变体在板端输出的掩码稳定性得分精确一致至小数点后四位（`0.9686` 与 `0.9691`）。

## 3. 浮点 ONNX vs. C1200 INT8 COCO 精度对比（100 张独立留出 `val2017` 图像，346 实例）

| 变体 | 浮点 Box mIoU (`stab`) | 量化 Box mIoU (`stab`) | Δ Box mIoU | 浮点 / 量化 Box `mask[0]` | 浮点 / 量化 Box IoU@0.5 | 浮点 / 量化 Point mIoU (`stab`) | 端到端 Box Logit Cos | `truck.jpg` 浮点↔量化 IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `edge_sam` | 79.86% | **78.36%** | **-1.50%** | 79.59% / **78.16%** | 93.64% / **93.64%** | 51.23% / **49.77%** | **0.9914** | **95.72%** |
| `edge_sam_3x` | 79.51% | **78.00%** | **-1.51%** | 79.13% / **78.18%** | 93.64% / **91.62%** | 53.24% / **49.93%** | **0.9872** | **93.11%** |

---

## 4. Kalos A1000 板端实测性能与真机 COCO 精度（BSTNNX 8.3.1）

以下数据均在 **NX-3000-D008-M** 开发板（`libbsnnrt.so.0.13.0`、`bstnpu-v0.2.3`、`fw master-v8.0.0`）上实测获得。

### 4.1 分段 `bsnn_sample_internal` 性能（Kalos A1000）

| 变体 | 模块 | 总分配内存 | `bsnn_sample` FPS (默认) | `bsnn_sample` FPS (`-p 1`) |
|---|---|---:|---:|---:|
| `edge_sam` | `encoder_part1` | 0.11 GB | **26.25** | **22.20** |
| `edge_sam` | `encoder_part2` | 0.09 GB | **42.70** | **36.41** |
| `edge_sam` | `decoder` | 0.03 GB | **13.12** | **10.70** |
| `edge_sam_3x` | `encoder_part1` | 0.11 GB | **25.74** | **22.08** |
| `edge_sam_3x` | `encoder_part2` | 0.09 GB | **44.22** | **37.06** |
| `edge_sam_3x` | `decoder` | 0.03 GB | **13.13** | **10.70** |

### 4.2 端到端 C++（`edgesam-a1000`）与 Python（`pybsnn_demo.py`）性能（`truck.jpg`）

| 变体与提示 | Prep (ms) | Enc1 (ms) | Bridge12 (ms) | Enc2 (ms) | Bridge2Dec + Prompt (ms) | Dec (ms) | Post (ms) | 总 NPU (ms / FPS) | C++ 端到端 (ms / FPS) | PyBSNN 端到端 (ms) | 最佳掩码 / 稳定性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `edge_sam`（框 `75,275,1725,850`） | 10.34 | 44.07 | 3.28 | 27.02 | 20.06 + 0.025 | 93.26 | 11.68 | **164.47 / 6.08** | **209.51 / 4.77** | 665.90 | `mask[3]` / `0.5358` |
| `edge_sam`（点 `500,375`） | 10.18 | 43.84 | 3.27 | 26.78 | 19.97 + 0.020 | 93.20 | 11.77 | **163.79 / 6.11** | **209.90 / 4.76** | — | `mask[1]` / `0.7936` |
| `edge_sam_3x`（框 `75,275,1725,850`） | 10.61 | 44.68 | 3.28 | 27.21 | 20.01 + 0.026 | 93.59 | 11.96 | **165.30 / 6.05** | **211.55 / 4.73** | 644.15 | `mask[3]` / `0.6791` |

NX-3000-D008-M 板端 C++ 与 PyBSNN 稳定性得分精确一致至小数点后四位（`0.5358` 与 `0.6791`）。

### 4.3 Kalos A1000 真机 COCO 精度实测（100 张留出 `val2017` 图像，347 个提示实例）

| 变体 | 浮点 Box mIoU (`stab`) | NX-3000-D008-M Box mIoU (`stab`) | NX-3000-D008-M Box `mask[0]` | NX-3000-D008-M Box IoU@0.5 / @0.75 | NX-3000-D008-M Box Dice | NX-3000-D008-M Box Oracle | NX-3000-D008-M Point mIoU (`stab` / Oracle) |
|---|---:|---:|---:|:---:|---:|---:|:---:|
| `edge_sam` | 79.86% | **67.17%** | 61.27% | **81.84%** / 43.80% | **78.27%** | 69.87% | 21.99% / 47.60% |
| `edge_sam_3x` | 79.51% | **70.90%** | **69.11%** | **86.46%** / **53.03%** | **81.18%** | **73.36%** | 22.50% / 46.48% |
