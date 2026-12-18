# edgesam · `edge_sam_3x_encoder_part1-c1200`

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
| Latency (median) | **20.365 ms** (rounds: 20.461, 20.353, 20.365 ms, 20 inferences per round) |
| Equivalent rate | **49.10 FPS** |
| Probe latency | 20.285 ms |
| NPU memory | 140.3 MiB (weights 0.3 MiB, internal 134.0 MiB, I/O 6.0 MiB) |
| Stability | 239 inferences in 5.01 s, 0 failures |
| `edge_sam_3x` (each package once) | **70.605 ms / 14.16 FPS** |
| Model UID | `0x0b28f3a8` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 1024 × 1024 × 3 × 1 | UINT8 | WHD |
| out 0 | 96 × 128 × 128 × 1 | INT16 | DWH |

## Package

Directory `model/c1200/edge_sam_3x_encoder_part1-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `edge_sam_3x_encoder_part1.ModelGraph.bin` | 272 | `a93ad6926ca93f6f9476dd93fd81f379ec2fb89ce4bc7c2cd74bb9f2400957c2` |
| `edge_sam_3x_encoder_part1.ModelGraph.bin.txt` | 4,623 | `ab1d1482fb4c558639725eec272abfbb3c9dbbc5c272d8c51334f67fcf9a09e8` |
| `edge_sam_3x_encoder_part1.meta` | 1,582 | `ee6b622abb89ec6ddcc422c7310e099df1b2133357430ca994e0445f2aa0d2fc` |
| `edge_sam_3x_encoder_part1.sdag.bin` | 22,784 | `010812cdff68cff5b3acb9b73872b24431c540ade2b14f8891e695eed15f1d42` |
| `weights.bin` | 290,112 | `c8277134c40cc6203f7f2f2afa6e44503a15da071e4956ecebc556d79e44bff3` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/edge_sam_3x_encoder_part1-c1200
```
