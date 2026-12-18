# edgesam · `edge_sam_encoder_part1-a1000`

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
| Latency (median) | **42.727 ms** (rounds: 42.724, 42.727, 42.758 ms, 20 inferences per round) |
| Equivalent rate | **23.40 FPS** |
| Probe latency | 42.743 ms |
| NPU memory | 115.3 MiB (weights 0.3 MiB, internal 109.0 MiB, I/O 6.0 MiB) |
| Stability | 115 inferences in 5.03 s, 0 failures |
| `edge_sam` (each package once) | **157.420 ms / 6.35 FPS** |
| Model UID | `0x1f94537d` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 1024 × 1024 × 3 × 1 | UINT8 | WHD |
| out 0 | 96 × 128 × 128 × 1 | INT16 | DWH |

## Package

Directory `model/a1000/edge_sam_encoder_part1-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `edge_sam_encoder_part1.ModelGraph.bin` | 272 | `a93ad6926ca93f6f9476dd93fd81f379ec2fb89ce4bc7c2cd74bb9f2400957c2` |
| `edge_sam_encoder_part1.ModelGraph.bin.txt` | 4,623 | `ab1d1482fb4c558639725eec272abfbb3c9dbbc5c272d8c51334f67fcf9a09e8` |
| `edge_sam_encoder_part1.meta` | 1,582 | `7327990fb46ef48a3411b499f9859ef2c16e32466c252b4db025c52fbb495a8a` |
| `edge_sam_encoder_part1.sdag.bin` | 22,784 | `30688fcfc3174fd1628619ca01b1a743ca4e1524ed6a8efa0e144fcece1b3f4d` |
| `weights.bin` | 288,384 | `288b6b94e5f7fbdac781a3d285f22a5046aaa446cdac7722e06cc228c365761c` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/edge_sam_encoder_part1-a1000
```
