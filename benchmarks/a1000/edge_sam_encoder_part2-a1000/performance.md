# edgesam · `edge_sam_encoder_part2-a1000`

NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `edge_sam`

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
| Latency (median) | **26.189 ms** (rounds: 26.197, 26.189, 26.189 ms, 20 inferences per round) |
| Equivalent rate | **38.18 FPS** |
| Probe latency | 26.227 ms |
| NPU memory | 96.0 MiB (weights 5.7 MiB, internal 86.9 MiB, I/O 3.5 MiB) |
| Stability | 188 inferences in 5.01 s, 0 failures |
| `edge_sam` (each package once) | **157.420 ms / 6.35 FPS** |
| Model UID | `0x0ae3cbd6` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 96 × 128 × 128 × 1 | INT8 | DWH |
| out 0 | 256 × 64 × 64 × 1 | INT16 | DWH |

## Package

Directory `model/a1000/edge_sam_encoder_part2-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `edge_sam_encoder_part2.ModelGraph.bin` | 776 | `2df42fbd311b83b1de7c14812e57ddbdad24de930cf0732892299c3ed5a5e2ac` |
| `edge_sam_encoder_part2.ModelGraph.bin.txt` | 13,665 | `88cd9100deb4c2500a83b6a680e1b25055a87ff266f176220e523d1c2c6e5e33` |
| `edge_sam_encoder_part2.meta` | 1,601 | `a9bd20c1ef4ec547375e55b365f48318f1041c424fec438d30fac27b8ac0b183` |
| `edge_sam_encoder_part2.sdag.bin` | 64,000 | `bfb2b47115d29047b20fe990872b8e8575fea6dda42ea0c99164f935256b35b6` |
| `weights.bin` | 5,942,208 | `4647f7946e7b02ada3f49ac35c21a7b6b2493bf19b185fa7e6d304e6c97bac78` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/edge_sam_encoder_part2-a1000
```
