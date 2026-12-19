English | [简体中文](./README_cn.md)

# EdgeSAM

Supported platforms: **NX-3000-D008-M** and **NX-5000-D016-M**.

Deployment sample of **EdgeSAM** (Prompt-in-the-Loop Distilled Segment Anything, both official **`edge_sam`** and **`edge_sam_3x`** variants, `1024×1024` letterbox, interactive **point & box prompted** zero-shot segmentation): three-stage static ONNX assets & YAML conversion configs, precompiled 5-file model packages, Python (`pybsnn`) & C++ (`libbsnnrt`) three-stage runtimes, and on-board benchmark/accuracy reports.

## Overview

- **Task**: Promptable Zero-Shot Image Segmentation (Box & Point Prompts)
- **Paper**: *EdgeSAM: Prompt-In-the-Loop Distillation for On-Device Deployment of SAM* (https://arxiv.org/abs/2312.06660)
- **Official Implementation**: Chong Zhou et al. (S-Lab License 1.0) — https://github.com/chongzhou96/EdgeSAM
- **Three-Stage NX-5000-D016-M NPU Architecture**:
  - **Encoder Part 1 (`*_encoder_part1`, NPU)**: RepViT stem + Stage 1 (`1024×1024` WHD UINT8 BGR planar input, on-chip Prep BGR→RGB + mean `[123.675, 116.28, 103.53]` + exact `2^-12` scale `[0.01708984375, 0.017578125, 0.017333984375]`) -> `stage1_feat [1, 96, 128, 128]` DWH (`0.14 GB`).
  - **CPU Bridge 1→2**: Direct DWH requantization into Encoder Part 2 BSNN input buffer (`~1.63 ms`).
  - **Encoder Part 2 (`*_encoder_part2`, NPU)**: RepViT Stages 2–4 + multi-scale fusion + neck -> `image_embeddings [1, 256, 64, 64]` DWH (`0.09 GB`).
  - **CPU Prompt Encoder + Bridge 2→Dec**: Encodes arbitrary point or box coordinates into `sparse_prompt_embeddings [1, 256, 1, 2]` in **`0.009 ms`** using a 6 KB weight table (`*_prompt_weights.bin`), while requantizing `image_embeddings` to WHD (`~2.82 ms`).
  - **Mask Decoder (`*_decoder`, NPU)**: Two-Way Transformer + 4-mask hypernetwork -> `masks [1, 4, 256, 256]` + `iou_predictions [1, 4]` (`0.07 GB`), supporting cached-embedding interactive re-prompting at **`~30.9 FPS`**.
- **Quantization Optimization**:
  - Preserved static Opset-17 GELU topology fuses all 27 encoder GELUs and 2 decoder GELUs into native NPU `BstGelu` ops with zero DSP fallback.
  - INT8 quantization combines stage-wise **SmoothQuant (`alpha = 0.85`)** on RepViT residual branches with neck channel attenuation and `percentile_0.999` calibration.
  - For the 4096-element matrix multiplication on NX-5000-D016-M, the decoder hypernetwork uses an equivalent 4D broadcast `Mul + Conv2d(32, 1, k=1)` (`mask_cos = 1.000000`). With `weight_perchannel` (`minmax`) calibration, the self-attention logits reach an on-board cosine similarity of `0.9938–0.9940`.

## NPU inference benchmark

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `edge_sam_3x` | 3 | 157.470 / 6.35 ([1](benchmarks/a1000/edge_sam_3x_encoder_part1-a1000/performance.md) [2](benchmarks/a1000/edge_sam_3x_encoder_part2-a1000/performance.md) [3](benchmarks/a1000/edge_sam_3x_decoder-a1000/performance.md)) | 70.605 / 14.16 ([1](benchmarks/c1200/edge_sam_3x_encoder_part1-c1200/performance.md) [2](benchmarks/c1200/edge_sam_3x_encoder_part2-c1200/performance.md) [3](benchmarks/c1200/edge_sam_3x_decoder-c1200/performance.md)) |
| `edge_sam` | 3 | 157.420 / 6.35 ([1](benchmarks/a1000/edge_sam_encoder_part1-a1000/performance.md) [2](benchmarks/a1000/edge_sam_encoder_part2-a1000/performance.md) [3](benchmarks/a1000/edge_sam_decoder-a1000/performance.md)) | 70.642 / 14.16 ([1](benchmarks/c1200/edge_sam_encoder_part1-c1200/performance.md) [2](benchmarks/c1200/edge_sam_encoder_part2-c1200/performance.md) [3](benchmarks/c1200/edge_sam_decoder-c1200/performance.md)) |

Numbered links lead to individual reports. See [test conditions and reproduction commands](./evaluator/README.md).

The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The original C++ demo includes input and output memory synchronization.

## Supported Models (Aura C1200, `1024×1024`)

| Model | Float Box mIoU | NX-5000-D016-M INT8 Box mIoU | Box IoU@0.5 | Float / INT8 Point mIoU | C++ E2E FPS (Med) | Total Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `edge_sam` *(default)* | 79.86% | **78.36%** (`-1.50%`) | **93.64%** | 51.23% / **49.77%** | **12.19** (82.01 ms) | 0.30 GB |
| `edge_sam_3x` | 79.51% | **78.00%** (`-1.51%`) | **91.62%** | 53.24% / **49.93%** | **12.20** (81.96 ms) | 0.30 GB |

COCO metrics are measured on **100 strictly held-out COCO `val2017` images** (346 instances, disjoint from the 100 calibration images). C++ latencies are post-warmup medians (`-w 5 -n 20`) on NX-5000-D016-M (`libbsnnrt.so.0.13.0`, `truck.jpg` `1800×1200`).

## Supported Models (Kalos A1000, `1024×1024`, On-Board Verified)

| Model | Float Box mIoU | NX-3000-D008-M On-Board Box mIoU (`stab`) | Box IoU@0.5 | NX-3000-D008-M Box Dice | C++ E2E FPS (Med) | Total Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `edge_sam` *(default)* | 79.86% | **67.17%** (Oracle `69.87%`) | **81.84%** | **78.27%** | **4.77** (209.51 ms) | 0.23 GB |
| `edge_sam_3x` | 79.51% | **70.90%** (Oracle `73.36%`) | **86.46%** | **81.18%** | **4.73** (211.55 ms) | 0.23 GB |

> [!NOTE]
> On NX-3000-D008-M, `DspSoftmax` splits `dim=4096` cross-attention softmax into 4×1024 `ExpEdp + Div` blocks. The NX-3000-D008-M decoder ONNX inserts exact `ReduceMax -> Sub -> Clip(-12, 0)` prior to the 3 `dim=4096` Softmax ops plus a `Gather`-based slice rewrite and compiles with `enable_dsp_custom: false` + `memory_auto_management: true`. Both decoders produce matching C++ and PyBSNN masks on board (`edge_sam_3x` box `70.90%` mIoU / `86.46%` IoU@50 on 100 held-out COCO images).

## Layout

```text
.
├── conversion/                   # 6 NX-5000-D016-M + 6 NX-3000-D008-M YAMLs and 3-stage static ONNX assets
├── evaluator/                    # Full NX-5000-D016-M & NX-3000-D008-M benchmarks and 100-image Float vs Quant COCO metrics
├── model/                        # Precompiled NX-5000-D016-M (c1200/) & NX-3000-D008-M (a1000/) 5-file packages + prompt weights
├── runtime/python/               # PyBSNN 3-stage Python runtime (auto-detects NX-5000-D016-M / NX-3000-D008-M)
├── runtime/cpp/                  # C++ 3-stage runtime source, build.sh [c1200|a1000], run_demo.sh, bundled usr/ SDK
├── runtime/prebuild/             # Cross-compiled AArch64 binaries (edgesam-c1200, edgesam-a1000)
└── test_data/                    # Input image (truck.jpg) + verified board box/point outputs
```

## Quick start

Copy the repository to the target board with its directory structure and executable permissions intact. Use `a1000` for NX-3000-D008-M and `c1200` for NX-5000-D016-M. The board needs libbsnnrt 0.13.0. The Python examples also require PyBSNN for the installed image, NumPy and OpenCV. Run each example separately from the repository root on the board.

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py)
(cd runtime/python && python3 pybsnn_demo.py edge_sam_3x)
(cd runtime/python && python3 pybsnn_demo.py --point 500,375)
(cd runtime/python && python3 pybsnn_demo.py --all)
```

### C++

Skip compilation when using the supplied binaries. The launcher selects the package for the detected board.

```bash
(cd runtime/cpp && bash run_demo.sh)
(cd runtime/cpp && bash run_demo.sh edge_sam_3x)
(cd runtime/cpp && bash run_demo.sh --point)
(cd runtime/cpp && bash run_demo.sh --all)
```

### Optional host cross-compilation

From the repository root in the SDK container supplied for the target board, choose one command for that platform.

```bash
# NX-5000-D016-M
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
# NX-3000-D008-M
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

Deploy the resulting binary from `runtime/prebuild/` with the repository, including `model/`, `test_data/` and runtime dependencies. Run the C++ example above on the board.

## On-Board Visual Results

| Box Prompt (`75,275,1725,850`) | Point Prompt (`500,375`) |
| :---: | :---: |
| ![box](./test_data/edge_sam_truck_box.jpg) | ![point](./test_data/edge_sam_truck_point.jpg) |

## Evaluation

Full NX-5000-D016-M `bsnn_sample_internal`, C++ `libbsnnrt` breakdown benchmarks, PyBSNN consistency results, and 100-image Float vs. Quantized COCO evaluation tables are in [`evaluator/README.md`](./evaluator/README.md).
