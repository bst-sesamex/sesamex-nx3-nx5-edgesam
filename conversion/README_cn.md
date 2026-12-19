[English](./README.md) | 简体中文

# EdgeSAM 模型转换（BSTNNX 8.3.1，C1200 & A1000）

本目录包含全部三段式 NPU 友好静态 ONNX 资产（位于 `assets/<variant>/`，含 NX-3000-D008-M 分片 Softmax 解码器 ONNX）、6 KB CPU 提示编码权重（`<variant>_prompt_weights.bin`）以及 **12** 份可复现的转换 YAML 配置（6 份 NX-5000-D016-M + 6 份 NX-3000-D008-M：`configs/c1200/<variant>_{encoder_part1,encoder_part2,decoder}_c1200.yaml` 与 `configs/a1000/<variant>_{encoder_part1,encoder_part2,decoder}_a1000.yaml`）。

## 预处理与导出要点

- **输入规格**：`1024×1024` BGR letterbox（保持长宽比缩放至长边 `1024`，左上角对齐，右/下边缘以 BGR `(104, 116, 124)` 填充）。
- **Encoder Part 1 硬件 Prep**：`source_image_format: BGR`、`target_image_format: RGB`、`mean: [123.675, 116.28, 103.53]`、`scale: [0.01708984375, 0.017578125, 0.017333984375]`（精确 `2^-12` 倍数，对应 ImageNet 方差 `[58.395, 57.12, 57.375]`）。
- **Encoder 量化策略（`part1` 与 `part2`）**：`accuracy_level: 2`、`weight_perchannel`、`calibration_method: percentile_0.999`、`size_limit: 50`、`enable_multiprocess: "False"`；已内置数学严格等价的分阶段残差流 SmoothQuant（`alpha = 0.85`）、Neck 缩放并保留完整 Opset-17 GELU 结构以实现 100% 原生 `BstGelu` 融合。
- **Decoder 量化策略**：`accuracy_level: 2`、`weight_perchannel`（`minmax`）、`size_limit: 50`；超网络等价重写为 4D 广播 `Mul + Conv2d(32, 1, k=1)`（`mask_cos = 1.000000`），避免 KL 截断自注意力 `pre-softmax` 峰值区间。在 **NX-3000-D008-M** 上，解码器配置采用 `device_engine: A1000B0` 与分片 Softmax 适配以满足 NX-3000-D008-M DSP 约束。
- **校准数据目录**：
  - `./calibration_data/encoder_images/`：50–100 张 `1024×1024` letterbox BGR PNG 图像。
  - `./calibration_data/encoder_part2_<variant>/`：由 `encoder_part1` 在校准图上输出的 50 个 `[1, 96, 128, 128]` `.npy` 特征张量。
  - `./calibration_data/decoder_<variant>/{image_embeddings,sparse_prompt_embeddings}/`：50 组成对 `.npy` 张量（`[1, 256, 64, 64]` 与 `[1, 256, 1, 2]`）。

## 复现编译命令

在 `bsnn_tools:8.3.1` 容器中运行：

```bash
cd conversion

# NX-5000-D016-M
bstnnx_run --config configs/c1200/edge_sam_encoder_part1_c1200.yaml --result_dir ./output/edge_sam_enc1_c1200 --extra save_output_level=1
bstnnx_run --config configs/c1200/edge_sam_encoder_part2_c1200.yaml --result_dir ./output/edge_sam_enc2_c1200 --extra save_output_level=1
bstnnx_run --config configs/c1200/edge_sam_decoder_c1200.yaml       --result_dir ./output/edge_sam_dec_c1200  --extra save_output_level=1

# NX-3000-D008-M
bstnnx_run --config configs/a1000/edge_sam_encoder_part1_a1000.yaml --result_dir ./output/edge_sam_enc1_a1000 --extra save_output_level=1
bstnnx_run --config configs/a1000/edge_sam_encoder_part2_a1000.yaml --result_dir ./output/edge_sam_enc2_a1000 --extra save_output_level=1
bstnnx_run --config configs/a1000/edge_sam_decoder_a1000.yaml       --result_dir ./output/edge_sam_dec_a1000  --extra save_output_level=1
```
