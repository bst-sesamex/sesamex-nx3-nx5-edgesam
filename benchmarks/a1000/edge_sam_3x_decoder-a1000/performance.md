# edgesam · `edge_sam_3x_decoder-a1000`

NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `edge_sam_3x`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **88.544 ms** (rounds: 88.575, 88.519, 88.544 ms, 8 inferences per round) |
| Equivalent rate | **11.29 FPS** |
| Probe latency | 88.611 ms |
| NPU memory | 26.3 MiB (weights 14.3 MiB, internal 9.0 MiB, I/O 3.0 MiB) |
| Stability | 57 inferences in 5.07 s, 0 failures |
| `edge_sam_3x` (each package once) | **157.470 ms / 6.35 FPS** |
| Model UID | `0x3daf6875` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 64 × 64 × 256 × 1 | INT8 | WHD |
| in 1 | 2 × 1 × 256 × 1 | INT16 | WHD |
| out 0 | 4 × 256 × 256 × 1 | INT16 | DWH |
| out 1 | 4 × 1 × 1 × 1 | UINT8 | DWH |

## Package

Directory `model/a1000/edge_sam_3x_decoder-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `edge_sam_3x_decoder.ModelGraph.bin` | 1,216 | `3e14ed3276caa0fad930bb0df84cc2d05261fb1a29800a321174b18f14ef5567` |
| `edge_sam_3x_decoder.ModelGraph.bin.txt` | 21,074 | `e0b1e03528a25fe281a1423c78795fbbbf34c5b0cebde299e87b4bd4f8988586` |
| `edge_sam_3x_decoder.meta` | 2,762 | `11624a13c76df1f9f5cf3b61f953a94a931686507748be072a499bc48dfe828d` |
| `edge_sam_3x_decoder.sdag.bin` | 2,601,984 | `51b3ea93456708faf4a8575bd1159dd37603da4ee64a8964a41ffe07d2294539` |
| `weights.bin` | 14,959,616 | `e3723a8d5ff6dda3e1bf14b18029d95f7b12aa25f2204cdc80ae3cb7b9d3dbf6` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/edge_sam_3x_decoder-a1000
```
