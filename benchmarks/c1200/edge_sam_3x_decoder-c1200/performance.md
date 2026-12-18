# edgesam · `edge_sam_3x_decoder-c1200`

NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `edge_sam_3x`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **32.234 ms** (rounds: 32.228, 32.253, 32.234 ms, 20 inferences per round) |
| Equivalent rate | **31.02 FPS** |
| Probe latency | 32.679 ms |
| NPU memory | 69.3 MiB (weights 12.4 MiB, internal 53.9 MiB, I/O 3.0 MiB) |
| Stability | 155 inferences in 5.03 s, 0 failures |
| `edge_sam_3x` (each package once) | **70.605 ms / 14.16 FPS** |
| Model UID | `0x21ed1032` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 64 × 64 × 256 × 1 | INT8 | WHD |
| in 1 | 2 × 1 × 256 × 1 | INT16 | WHD |
| out 0 | 4 × 256 × 256 × 1 | INT16 | DWH |
| out 1 | 4 × 1 × 1 × 1 | UINT8 | DWH |

## Package

Directory `model/c1200/edge_sam_3x_decoder-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `edge_sam_3x_decoder.ModelGraph.bin` | 820 | `2d82423a00641792fc975549818dbc36f36166006be35610df127b037c9d2a90` |
| `edge_sam_3x_decoder.ModelGraph.bin.txt` | 14,184 | `b4012750c0c9001681af202dc47dfb5f1ae2ddc43ac2517ac2cbc9f0b9227100` |
| `edge_sam_3x_decoder.meta` | 2,757 | `61615717a04252942ff410d57ac349739a43535c703cb7b245c930c323c85880` |
| `edge_sam_3x_decoder.sdag.bin` | 86,272 | `210564d2c24d59a0158c1a405f9e0f191d91029bd3b022342cc346bb3d72b5d3` |
| `weights.bin` | 13,034,752 | `26056c674f9c0db2cb7670cb99e548951eee9f322ae26009ed067871b11dbde1` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/edge_sam_3x_decoder-c1200
```
