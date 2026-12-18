English | [简体中文](./README_cn.md)

# EdgeSAM Precompiled Models (C1200 & A1000)

See [current performance](../README.md) and [the per-package protocol](../evaluator/README.md). The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The original C++ demo includes input and output memory synchronization.

- `c1200/` contains **6** precompiled Aura C1200 model packages (3 stages × 2 variants: `edge_sam` and `edge_sam_3x`) compiled with BSTNNX `8.3.1`, plus the two 6 KB CPU prompt encoder weight binaries (`edge_sam_prompt_weights.bin`, `edge_sam_3x_prompt_weights.bin`).
- `a1000/` contains **6** precompiled Kalos A1000 (`A1000B0`) model packages (3 stages × 2 variants) compiled with BSTNNX `8.3.1`, plus the two 6 KB CPU prompt encoder weight binaries. Both decoders were tested end to end on Kalos A1000 using 100 COCO images.

Each `<variant>_{encoder_part1,encoder_part2,decoder}-{c1200,a1000}/` directory contains the standard 5-file BSNN package:
- `<name>.meta`
- `<name>.ModelGraph.bin`
- `<name>.ModelGraph.bin.txt`
- `<name>.sdag.bin`
- `weights.bin`

## Aura C1200 (`c1200/`)

| Variant | Encoder Part 1 (Mem) | Encoder Part 2 (Mem) | Mask Decoder (Mem) | Prompt Weights |
|---|---|---|---|---|
| `edge_sam` | `edge_sam_encoder_part1-c1200` (0.14 GB) | `edge_sam_encoder_part2-c1200` (0.09 GB) | `edge_sam_decoder-c1200` (0.07 GB) | `edge_sam_prompt_weights.bin` (6 KB) |
| `edge_sam_3x` | `edge_sam_3x_encoder_part1-c1200` (0.14 GB) | `edge_sam_3x_encoder_part2-c1200` (0.09 GB) | `edge_sam_3x_decoder-c1200` (0.07 GB) | `edge_sam_3x_prompt_weights.bin` (6 KB) |

## Kalos A1000 (`a1000/`)

| Variant | Encoder Part 1 (Mem) | Encoder Part 2 (Mem) | Mask Decoder (Mem) | Prompt Weights |
|---|---|---|---|---|
| `edge_sam` | `edge_sam_encoder_part1-a1000` (0.11 GB) | `edge_sam_encoder_part2-a1000` (0.09 GB) | `edge_sam_decoder-a1000` (0.03 GB) | `edge_sam_prompt_weights.bin` (6 KB) |
| `edge_sam_3x` | `edge_sam_3x_encoder_part1-a1000` (0.11 GB) | `edge_sam_3x_encoder_part2-a1000` (0.09 GB) | `edge_sam_3x_decoder-a1000` (0.03 GB) | `edge_sam_3x_prompt_weights.bin` (6 KB) |
