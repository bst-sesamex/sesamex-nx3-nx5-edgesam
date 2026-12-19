English | [简体中文](./README_cn.md)

# EdgeSAM Model Conversion (BSTNNX 8.3.1, C1200 & A1000)

This directory contains all static NPU-friendly ONNX assets (3 stages × 2 variants under `assets/<variant>/`, plus NX-3000-D008-M split-softmax decoder ONNXs), the 6 KB CPU prompt encoder weight tables (`<variant>_prompt_weights.bin`), and **12** reproducible YAML configurations (6 NX-5000-D016-M + 6 NX-3000-D008-M: `configs/c1200/<variant>_{encoder_part1,encoder_part2,decoder}_c1200.yaml` and `configs/a1000/<variant>_{encoder_part1,encoder_part2,decoder}_a1000.yaml`).

## Preprocessing & Export Summary

- **Input Resolution**: `1024×1024` BGR letterbox (aspect-ratio preserving resize to max side `1024`, top-left placement, bottom/right padded with BGR `(104, 116, 124)`).
- **Hardware Prep (Encoder Part 1)**: `source_image_format: BGR`, `target_image_format: RGB`, `mean: [123.675, 116.28, 103.53]`, `scale: [0.01708984375, 0.017578125, 0.017333984375]` (exact `2^-12` multiples matching ImageNet std `[58.395, 57.12, 57.375]`).
- **Encoder Quantization Policy (`part1` & `part2`)**: `accuracy_level: 2`, `quantization_method: weight_perchannel`, `calibration_method: percentile_0.999`, `size_limit: 50`, `enable_multiprocess: "False"`, with mathematically exact per-stage residual-stream SmoothQuant (`alpha = 0.85`), neck scaling, and preserved Opset-17 GELU topology for 100% native `BstGelu` fusion.
- **Decoder Quantization Policy**: `accuracy_level: 2`, `quantization_method: weight_perchannel` (`minmax`), `size_limit: 50`, with 4D broadcast `Mul + Conv2d(32, 1, k=1)` hypernetwork rewrite (`mask_cos = 1.000000`) preserving self-attention pre-softmax logit range. On **NX-3000-D008-M**, decoder configs target `device_engine: A1000B0` with split-softmax adaptation to fit NX-3000-D008-M DSP constraints.
- **Calibration Data Layout**:
  - `./calibration_data/encoder_images/`: 50–100 `1024×1024` letterboxed BGR PNG images.
  - `./calibration_data/encoder_part2_<variant>/`: 50 `.npy` tensors `[1, 96, 128, 128]` produced by running `encoder_part1` on the calibration images.
  - `./calibration_data/decoder_<variant>/{image_embeddings,sparse_prompt_embeddings}/`: 50 paired `.npy` tensors (`[1, 256, 64, 64]` and `[1, 256, 1, 2]`).

## Reproducing Compilation

Inside the `bsnn_tools:8.3.1` Docker container:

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
