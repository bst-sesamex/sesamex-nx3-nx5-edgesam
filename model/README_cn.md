[English](./README.md) | 简体中文

# EdgeSAM 预编译模型包（C1200 & A1000）

本版 [统一测速结果](../README_cn.md) 与 [分包计时方法](../evaluator/README_cn.md) 使用同一测试流程。以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原 C++ 示例计入输入与输出内存同步。

- `c1200/` 目录包含 `edge_sam` 与 `edge_sam_3x` 两个变体的全部 **6** 套预编译 NX-5000-D016-M 模型包（每变体含 Encoder Part 1、Encoder Part 2 与 Mask Decoder 三段），由 BSTNNX `8.3.1` 编译；同时附带两份 6 KB CPU 提示编码权重文件（`edge_sam_prompt_weights.bin`、`edge_sam_3x_prompt_weights.bin`）。
- `a1000/` 目录包含两个变体的全部 **6** 套预编译 NX-3000-D008-M 模型包，由 BSTNNX `8.3.1` 编译，同样附带两份 6 KB 提示编码权重。两个解码器均已在 NX-3000-D008-M 上使用 100 张 COCO 图像完成端到端测试。

每个 `<variant>_{encoder_part1,encoder_part2,decoder}-{c1200,a1000}/` 目录均包含标准五件套文件：
- `<name>.meta`
- `<name>.ModelGraph.bin`
- `<name>.ModelGraph.bin.txt`
- `<name>.sdag.bin`
- `weights.bin`

## Aura C1200（`c1200/`）

| 变体 | Encoder Part 1（显存） | Encoder Part 2（显存） | Mask Decoder（显存） | 提示编码权重 |
|---|---|---|---|---|
| `edge_sam` | `edge_sam_encoder_part1-c1200` (0.14 GB) | `edge_sam_encoder_part2-c1200` (0.09 GB) | `edge_sam_decoder-c1200` (0.07 GB) | `edge_sam_prompt_weights.bin` (6 KB) |
| `edge_sam_3x` | `edge_sam_3x_encoder_part1-c1200` (0.14 GB) | `edge_sam_3x_encoder_part2-c1200` (0.09 GB) | `edge_sam_3x_decoder-c1200` (0.07 GB) | `edge_sam_3x_prompt_weights.bin` (6 KB) |

## Kalos A1000（`a1000/`）

| 变体 | Encoder Part 1（显存） | Encoder Part 2（显存） | Mask Decoder（显存） | 提示编码权重 |
|---|---|---|---|---|
| `edge_sam` | `edge_sam_encoder_part1-a1000` (0.11 GB) | `edge_sam_encoder_part2-a1000` (0.09 GB) | `edge_sam_decoder-a1000` (0.03 GB) | `edge_sam_prompt_weights.bin` (6 KB) |
| `edge_sam_3x` | `edge_sam_3x_encoder_part1-a1000` (0.11 GB) | `edge_sam_3x_encoder_part2-a1000` (0.09 GB) | `edge_sam_3x_decoder-a1000` (0.03 GB) | `edge_sam_3x_prompt_weights.bin` (6 KB) |
