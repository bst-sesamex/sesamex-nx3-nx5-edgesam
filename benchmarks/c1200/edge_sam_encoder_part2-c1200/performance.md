# edgesam · `edge_sam_encoder_part2-c1200`

NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `edge_sam`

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
| Latency (median) | **18.009 ms** (rounds: 18.030, 17.994, 18.009 ms, 20 inferences per round) |
| Equivalent rate | **55.53 FPS** |
| Probe latency | 18.064 ms |
| NPU memory | 96.0 MiB (weights 5.7 MiB, internal 86.9 MiB, I/O 3.5 MiB) |
| Stability | 274 inferences in 5.01 s, 0 failures |
| `edge_sam` (each package once) | **70.642 ms / 14.16 FPS** |
| Model UID | `0x0cba9719` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 96 × 128 × 128 × 1 | INT8 | DWH |
| out 0 | 256 × 64 × 64 × 1 | INT16 | DWH |

## Package

Directory `model/c1200/edge_sam_encoder_part2-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `edge_sam_encoder_part2.ModelGraph.bin` | 776 | `2df42fbd311b83b1de7c14812e57ddbdad24de930cf0732892299c3ed5a5e2ac` |
| `edge_sam_encoder_part2.ModelGraph.bin.txt` | 13,665 | `88cd9100deb4c2500a83b6a680e1b25055a87ff266f176220e523d1c2c6e5e33` |
| `edge_sam_encoder_part2.meta` | 1,599 | `3aefafe40eddee595600a5af748860355bbf3b22bd7cb07cb8cd34e63ff47022` |
| `edge_sam_encoder_part2.sdag.bin` | 64,000 | `dcc26e79e1d754af9691fd8c4ab2c945ca298d22fe3c9278904d32c8aa7bc7d4` |
| `weights.bin` | 5,947,392 | `7b377e90e55fe37dbc8936ab0ee79eea7fab159b2c2544cc67947e25f264c9a0` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/edge_sam_encoder_part2-c1200
```
