# edgesam · `edge_sam_3x_encoder_part2-c1200`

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
| Latency (median) | **18.006 ms** (rounds: 18.018, 18.000, 18.006 ms, 20 inferences per round) |
| Equivalent rate | **55.54 FPS** |
| Probe latency | 17.994 ms |
| NPU memory | 96.0 MiB (weights 5.7 MiB, internal 86.9 MiB, I/O 3.5 MiB) |
| Stability | 274 inferences in 5.02 s, 0 failures |
| `edge_sam_3x` (each package once) | **70.605 ms / 14.16 FPS** |
| Model UID | `0x9e727d92` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 96 × 128 × 128 × 1 | INT8 | DWH |
| out 0 | 256 × 64 × 64 × 1 | INT16 | DWH |

## Package

Directory `model/c1200/edge_sam_3x_encoder_part2-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `edge_sam_3x_encoder_part2.ModelGraph.bin` | 776 | `2df42fbd311b83b1de7c14812e57ddbdad24de930cf0732892299c3ed5a5e2ac` |
| `edge_sam_3x_encoder_part2.ModelGraph.bin.txt` | 13,665 | `88cd9100deb4c2500a83b6a680e1b25055a87ff266f176220e523d1c2c6e5e33` |
| `edge_sam_3x_encoder_part2.meta` | 1,602 | `80b434e47764b664043341a0cb5e1b741e68d6260678f913fc790fb6c25edfab` |
| `edge_sam_3x_encoder_part2.sdag.bin` | 64,000 | `e2e30c08504039790ce9e3e7aa8ebe48cac62fef860f47adcdf371a13cd832de` |
| `weights.bin` | 5,942,656 | `76a2d2477840470437b3c3a8bf8be62ec72c9b6069cba4f4a4e8af845ffc451d` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/edge_sam_3x_encoder_part2-c1200
```
