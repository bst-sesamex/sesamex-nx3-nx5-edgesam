English | [简体中文](./README_cn.md)

# EdgeSAM Evaluation & Benchmark Report (Aura C1200)

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `edge_sam_3x` | 3 | 157.470 / 6.35 ([1](../benchmarks/a1000/edge_sam_3x_encoder_part1-a1000/performance.md) [2](../benchmarks/a1000/edge_sam_3x_encoder_part2-a1000/performance.md) [3](../benchmarks/a1000/edge_sam_3x_decoder-a1000/performance.md)) | 70.605 / 14.16 ([1](../benchmarks/c1200/edge_sam_3x_encoder_part1-c1200/performance.md) [2](../benchmarks/c1200/edge_sam_3x_encoder_part2-c1200/performance.md) [3](../benchmarks/c1200/edge_sam_3x_decoder-c1200/performance.md)) |
| `edge_sam` | 3 | 157.420 / 6.35 ([1](../benchmarks/a1000/edge_sam_encoder_part1-a1000/performance.md) [2](../benchmarks/a1000/edge_sam_encoder_part2-a1000/performance.md) [3](../benchmarks/a1000/edge_sam_decoder-a1000/performance.md)) | 70.642 / 14.16 ([1](../benchmarks/c1200/edge_sam_encoder_part1-c1200/performance.md) [2](../benchmarks/c1200/edge_sam_encoder_part2-c1200/performance.md) [3](../benchmarks/c1200/edge_sam_decoder-c1200/performance.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
for pkg in model/"$CHIP"/*/; do
    [ -f "$pkg/weights.bin" ] || continue
    printf "%s\n" "$pkg"
    sh tools/benchmark.sh "$pkg" || break
done
```

> The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The original C++ demo includes input and output memory synchronization.

All measurements below were collected directly on **SesameX NX-5000-D016-M** (`libbsnnrt.so.0.13.0`, kernel `bstnpu-v0.2.3`, firmware `master-v8.0.0`, BSTNNX `8.3.1`) at `1024×1024` letterbox resolution.

## 1. Per-Module `bsnn_sample_internal` Benchmarks (All 6 Packages)

| Variant | Module | Weight Size | Total Alloc Mem | `bsnn_sample` FPS (default) | `bsnn_sample` FPS (`-p 1`) |
|---|---|---:|---:|---:|---:|
| `edge_sam` | `encoder_part1` | 0.28 MB | 0.14 GB | **49.33** | **47.15** |
| `edge_sam` | `encoder_part2` | 5.67 MB | 0.09 GB | **55.94** | **54.87** |
| `edge_sam` | `decoder` | 12.43 MB | 0.07 GB | **31.10** | **30.38** |
| `edge_sam_3x` | `encoder_part1` | 0.28 MB | 0.14 GB | **49.33** | **47.03** |
| `edge_sam_3x` | `encoder_part2` | 5.67 MB | 0.09 GB | **55.91** | **54.70** |
| `edge_sam_3x` | `decoder` | 12.43 MB | 0.07 GB | **31.11** | **30.35** |

## 2. End-to-End C++ (`edgesam-c1200`) & Python (`pybsnn_demo.py`) Benchmarks

Measured on `truck.jpg` (`1800×1200`), C++ median of 20 runs after 5 warmups (`-w 5 -n 20`).

| Variant & Prompt | Prep (ms) | Enc1 (ms) | Bridge12 (ms) | Enc2 (ms) | Bridge2Dec + Prompt (ms) | Dec (ms) | Post (ms) | Total NPU (ms / FPS) | C++ E2E (ms / FPS) | PyBSNN E2E (ms / FPS) | Best Mask / Stability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `edge_sam` (Box `75,275,1725,850`) | 2.37 | 20.57 | 1.63 | 18.19 | 2.82 + 0.009 | 32.40 | 3.82 | **71.33 / 14.02** | **82.01 / 12.19** | 177.65 / 5.63 | `mask[0]` / `0.9686` |
| `edge_sam` (Point `500,375`) | — | — | — | — | — | — | — | **71.19 / 14.05** | **81.90 / 12.21** | — | `mask[2]` / `0.9580` |
| `edge_sam_3x` (Box `75,275,1725,850`) | 2.42 | 20.59 | 1.66 | 18.19 | 2.81 + 0.009 | 32.32 | 3.81 | **71.16 / 14.05** | **81.96 / 12.20** | 176.47 / 5.67 | `mask[0]` / `0.9691` |

- **Interactive Workflow**: Image encoding (`Enc1 + Enc2`) runs once per image in **`38.76–38.78 ms` (`25.8 FPS` NPU)**; subsequent point or box prompts decode on cached `image_embeddings` in **`32.32–32.40 ms` (`30.9 FPS` NPU)**.
- **C++ vs. PyBSNN Consistency**: Mask stability scores match to 4 decimal places (`0.9686` and `0.9691`) on both variants.

## 3. Float ONNX vs. C1200 INT8 COCO Metrics (100 Held-Out `val2017` Images, 346 Instances)

| Variant | Float Box mIoU (`stab`) | Quant Box mIoU (`stab`) | Δ Box mIoU | Float / Quant Box `mask[0]` | Float / Quant Box IoU@0.5 | Float / Quant Point mIoU (`stab`) | E2E Box Logit Cos | `truck.jpg` Float↔Quant IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `edge_sam` | 79.86% | **78.36%** | **-1.50%** | 79.59% / **78.16%** | 93.64% / **93.64%** | 51.23% / **49.77%** | **0.9914** | **95.72%** |
| `edge_sam_3x` | 79.51% | **78.00%** | **-1.51%** | 79.13% / **78.18%** | 93.64% / **91.62%** | 53.24% / **49.93%** | **0.9872** | **93.11%** |

---

## 4. Kalos A1000 On-Board Benchmarks & Real-Chip COCO Evaluation (BSTNNX 8.3.1)

Measured directly on **NX-3000-D008-M** (`libbsnnrt.so.0.13.0`, `bstnpu-v0.2.3`, `fw master-v8.0.0`).

### 4.1 Per-Module `bsnn_sample_internal` Benchmarks (Kalos A1000)

| Variant | Module | Total Alloc Mem | `bsnn_sample` FPS (default) | `bsnn_sample` FPS (`-p 1`) |
|---|---|---:|---:|---:|
| `edge_sam` | `encoder_part1` | 0.11 GB | **26.25** | **22.20** |
| `edge_sam` | `encoder_part2` | 0.09 GB | **42.70** | **36.41** |
| `edge_sam` | `decoder` | 0.03 GB | **13.12** | **10.70** |
| `edge_sam_3x` | `encoder_part1` | 0.11 GB | **25.74** | **22.08** |
| `edge_sam_3x` | `encoder_part2` | 0.09 GB | **44.22** | **37.06** |
| `edge_sam_3x` | `decoder` | 0.03 GB | **13.13** | **10.70** |

### 4.2 End-to-End C++ (`edgesam-a1000`) & Python (`pybsnn_demo.py`) Benchmarks (`truck.jpg`)

| Variant & Prompt | Prep (ms) | Enc1 (ms) | Bridge12 (ms) | Enc2 (ms) | Bridge2Dec + Prompt (ms) | Dec (ms) | Post (ms) | Total NPU (ms / FPS) | C++ E2E (ms / FPS) | PyBSNN E2E (ms) | Best Mask / Stability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `edge_sam` (Box `75,275,1725,850`) | 10.34 | 44.07 | 3.28 | 27.02 | 20.06 + 0.025 | 93.26 | 11.68 | **164.47 / 6.08** | **209.51 / 4.77** | 665.90 | `mask[3]` / `0.5358` |
| `edge_sam` (Point `500,375`) | 10.18 | 43.84 | 3.27 | 26.78 | 19.97 + 0.020 | 93.20 | 11.77 | **163.79 / 6.11** | **209.90 / 4.76** | — | `mask[1]` / `0.7936` |
| `edge_sam_3x` (Box `75,275,1725,850`) | 10.61 | 44.68 | 3.28 | 27.21 | 20.01 + 0.026 | 93.59 | 11.96 | **165.30 / 6.05** | **211.55 / 4.73** | 644.15 | `mask[3]` / `0.6791` |

C++ and PyBSNN produce identical stability scores (`0.5358` and `0.6791`) on NX-3000-D008-M.

### 4.3 Real On-Board A1000 COCO Metrics (100 Held-Out `val2017` Images, 347 Prompts)

| Variant | Float Box mIoU (`stab`) | NX-3000-D008-M Box mIoU (`stab`) | NX-3000-D008-M Box `mask[0]` | NX-3000-D008-M Box IoU@0.5 / @0.75 | NX-3000-D008-M Box Dice | NX-3000-D008-M Box Oracle | NX-3000-D008-M Point mIoU (`stab` / Oracle) |
|---|---:|---:|---:|:---:|---:|---:|:---:|
| `edge_sam` | 79.86% | **67.17%** | 61.27% | **81.84%** / 43.80% | **78.27%** | 69.87% | 21.99% / 47.60% |
| `edge_sam_3x` | 79.51% | **70.90%** | **69.11%** | **86.46%** / **53.03%** | **81.18%** | **73.36%** | 22.50% / 46.48% |
