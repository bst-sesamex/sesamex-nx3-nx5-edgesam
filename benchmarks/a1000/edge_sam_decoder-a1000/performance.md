# edgesam · `edge_sam_decoder-a1000`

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
| Latency (median) | **88.504 ms** (rounds: 88.551, 88.496, 88.504 ms, 8 inferences per round) |
| Equivalent rate | **11.30 FPS** |
| Probe latency | 88.597 ms |
| NPU memory | 26.3 MiB (weights 14.3 MiB, internal 9.0 MiB, I/O 3.0 MiB) |
| Stability | 57 inferences in 5.07 s, 0 failures |
| `edge_sam` (each package once) | **157.420 ms / 6.35 FPS** |
| Model UID | `0x0563f74a` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 64 × 64 × 256 × 1 | INT8 | WHD |
| in 1 | 2 × 1 × 256 × 1 | INT16 | WHD |
| out 0 | 4 × 256 × 256 × 1 | INT16 | DWH |
| out 1 | 4 × 1 × 1 × 1 | UINT8 | DWH |

## Package

Directory `model/a1000/edge_sam_decoder-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `edge_sam_decoder.ModelGraph.bin` | 1,216 | `bcf3e157a1205a9174b7c15ac201e24d952c878282f28e7415d7638c20335361` |
| `edge_sam_decoder.ModelGraph.bin.txt` | 21,074 | `4e55c88218b90efc1aa5ec41b75f918f609778d34f39ee9d1d98a211925c018b` |
| `edge_sam_decoder.meta` | 2,757 | `e991705595d8920a10bc2526c1c3e73da4b5e52e225013ff2234af0995c16484` |
| `edge_sam_decoder.sdag.bin` | 2,602,752 | `f9a10d4cf021c66b63dcdb24ee36f0b302359f8e83493f643778e916643d9570` |
| `weights.bin` | 14,959,616 | `671922144a1544c527f5c5da4da850f1438fe17c5d0497fe31bae3f738b78e68` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/edge_sam_decoder-a1000
```
