English | [简体中文](./README_cn.md)

# EdgeSAM C++ Runtime (Aura C1200 & Kalos A1000)

Use the SDK container supplied for the target platform. Run platform examples separately, starting in a fresh shell at the repository root and loading only the target SDK environment.

Three-stage C++ (`libbsnnrt.so` + OpenCV) deployment runtime supporting both `edge_sam` and `edge_sam_3x` with interactive `--box` and `--point` prompt encoding on CPU (`0.009 ms` on NX-5000-D016-M / `0.025 ms` on NX-3000-D008-M).

## Build (Cross-Compilation)

```bash
cd runtime/cpp

# NX-5000-D016-M (inside C1200 SDK)
./build.sh c1200

# NX-3000-D008-M (inside A1000 SDK)
./build.sh a1000
```

Compiled AArch64 binaries are installed to `../prebuild/edgesam-c1200` and `../prebuild/edgesam-a1000`.

## Run on Board (Aura C1200 / Kalos A1000)

```bash
cd runtime/cpp
./run_demo.sh                   # auto-detect platform, default: edge_sam (box prompt 75,275,1725,850)
./run_demo.sh a1000             # explicitly run on NX-3000-D008-M
./run_demo.sh a1000 edge_sam_3x # edge_sam_3x box prompt on NX-3000-D008-M
./run_demo.sh --point           # edge_sam point prompt (500,375)
./run_demo.sh --all             # run edge_sam (box + point) and edge_sam_3x (box)
```
