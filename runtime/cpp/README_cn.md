[English](./README.md) | 简体中文

# EdgeSAM C++ 运行时（Aura C1200 & Kalos A1000）

主机编译请使用目标平台配套的 SDK 容器。以下各平台示例独立执行。在新终端中从仓库根目录开始，按目标平台加载一个 SDK 环境。

基于 `libbsnnrt.so` 与 OpenCV 的三段式 C++ 推理应用，支持 `edge_sam` 与 `edge_sam_3x` 两个变体及 `--box` / `--point` 轻量级 CPU 提示编码（NX-5000-D016-M 上 `0.009 ms` / NX-3000-D008-M 上 `0.025 ms`）。

## 交叉编译

```bash
cd runtime/cpp

# NX-5000-D016-M（在 C1200 SDK 容器内）
./build.sh c1200

# NX-3000-D008-M（在 A1000 SDK 容器内）
./build.sh a1000
```

编译产物安装至 `../prebuild/edgesam-c1200` 与 `../prebuild/edgesam-a1000`。

## 板端运行（Aura C1200 / Kalos A1000）

```bash
cd runtime/cpp
./run_demo.sh                   # 自动识别平台，默认：edge_sam（框提示 75,275,1725,850）
./run_demo.sh a1000             # 指定在 NX-3000-D008-M 运行
./run_demo.sh a1000 edge_sam_3x # 在 NX-3000-D008-M 运行 edge_sam_3x
./run_demo.sh --point           # edge_sam 单点提示（500,375）
./run_demo.sh --all             # 依次运行 edge_sam（框 + 点）与 edge_sam_3x（框）
```
