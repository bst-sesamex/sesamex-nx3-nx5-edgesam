# edgesam · `edge_sam_3x_encoder_part1-a1000`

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
| Latency (median) | **42.710 ms** (rounds: 42.710, 42.714, 42.705 ms, 20 inferences per round) |
| Equivalent rate | **23.41 FPS** |
| Probe latency | 42.679 ms |
| NPU memory | 115.3 MiB (weights 0.3 MiB, internal 109.0 MiB, I/O 6.0 MiB) |
| Stability | 115 inferences in 5.03 s, 0 failures |
| `edge_sam_3x` (each package once) | **157.470 ms / 6.35 FPS** |
| Model UID | `0x8ce7e882` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 1024 × 1024 × 3 × 1 | UINT8 | WHD |
| out 0 | 96 × 128 × 128 × 1 | INT16 | DWH |

## Package

Directory `model/a1000/edge_sam_3x_encoder_part1-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `edge_sam_3x_encoder_part1.ModelGraph.bin` | 272 | `a93ad6926ca93f6f9476dd93fd81f379ec2fb89ce4bc7c2cd74bb9f2400957c2` |
| `edge_sam_3x_encoder_part1.ModelGraph.bin.txt` | 4,623 | `ab1d1482fb4c558639725eec272abfbb3c9dbbc5c272d8c51334f67fcf9a09e8` |
| `edge_sam_3x_encoder_part1.meta` | 1,585 | `b46a6168c503edb2e2da795de45960cb08c4454ef076c39e7fb628168b15d54d` |
| `edge_sam_3x_encoder_part1.sdag.bin` | 22,784 | `5b625fb670a30a48335857fec466c83088abf2af14f41895d310e78655309d8b` |
| `weights.bin` | 288,384 | `3846eaa6da71e5dec2a48b65f5c05a52afdf8204e5898792edb9eb2a34d1fb29` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/edge_sam_3x_encoder_part1-a1000
```
