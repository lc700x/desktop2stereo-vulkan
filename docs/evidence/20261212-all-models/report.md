# GPU Precision Matrix Report

This report covers the registered Desktop2Stereo depth model matrix. The FP16 run is the reference baseline; accelerated modes are accepted only when their inference remains on the GPU, label the requested precision, and pass finite/zero/quality gates.

- Planned models per platform: nvidia=63, amd=63
- Run status: partial
- Available/unavailable/failed model entries: nvidia=24/0/0; amd=7/0/0
- Evaluated rows: 174 (quantized rows: 143)
- Rows with NaN/Inf/zero failures: 0
- Rows with explicit fallback errors: 0
- Deployed rows rejecting GPU-only inference: 0
- Unsupported requested rows: 45
- Rows with quality-gate failures: 5
- Base/Large, DA3, Video-Depth, and Metric acceptance models passed: 15/23
- Speed-order rows passing INT4 > INT8 > FP8 > FP16: 1/24
- Quality gate: Spearman >= 0.90 and normalized MAE <= 0.10 against FP16.
- Benchmark protocol: nvidia warmup=10, iterations=50, temporal_frames=8; amd warmup=5, iterations=20, temporal_frames=8.
- Coverage limitation: this run is partial (24/63 NVIDIA and 7/63 AMD model entries). Remaining models were not completed in the available run window; several model downloads and MIGraphX FP8 calibration passes exceeded the timeout and caches were removed as requested.

## Coverage

| Platform | Planned models | Available | Unavailable | Passed models | Failed models | Mode rows |
|---|---:|---:|---:|---:|---:|---:|
| nvidia | 63 | 24 | 0 | 24 | 0 | 144 |
| amd | 63 | 7 | 0 | 7 | 0 | 30 |

## Environment

| Platform | GPU | Architecture | Torch | Accelerator |
|---|---|---|---|---|
| nvidia | NVIDIA GeForce RTX 5070 Ti | sm_120 | 2.11.0+cu128 | 10.14.1.48.post1 |
| amd | AMD Radeon RX 9060 XT | gfx1200 | 2.11.0+rocm10.1.0a20260822 | 0.1.2 |

## Precision exposure

| Platform | Model | Exposed precision modes |
|---|---|---|
| nvidia | Distill-Any-Depth-Small | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Distill-Any-Depth-Base | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Distill-Any-Depth-Large | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Depth-Anything-V2-Small | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Depth-Anything-V2-Base | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Depth-Anything-V2-Large | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | InfiniDepth-Small | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | InfiniDepth-SmallPlus | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | InfiniDepth-Base | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | InfiniDepth-Large | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | ZipDepth-Base | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | ZipDepth-Small | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Video-Depth-Anything-Small | FP16 |
| nvidia | Video-Depth-Anything-Base | FP16 |
| nvidia | Video-Depth-Anything-Large | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | DA3-SMALL | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | DA3-BASE | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | DA3-LARGE | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | DA3-GIANT | FP16 |
| nvidia | DA3METRIC-LARGE | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | DA3NESTED-GIANT-LARGE | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | DA3MONO-LARGE | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Small | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Base | FP16, INT8, FP8, NVFP4, INT4 |
| amd | Distill-Any-Depth-Small | FP16, FP8 |
| amd | Distill-Any-Depth-Base | FP16, INT4 |
| amd | Distill-Any-Depth-Large | FP16, INT8, FP8, INT4 |
| amd | Depth-Anything-V2-Small | FP16, INT8, FP8, INT4 |
| amd | Depth-Anything-V2-Base | FP16, INT8, FP8, INT4 |
| amd | Depth-Anything-V2-Large | FP16, INT8, FP8, INT4 |
| amd | InfiniDepth-Small | FP16, INT8, FP8, INT4 |

## Base/Large, DA3, Video-Depth, and Metric acceptance

A model passes this ledger only when FP16 and every exposed accelerated mode report `ok`; unsupported formats remain visible and do not count as a pass.

| Platform | Model | FP16 | INT8 | FP8 | INT4 | MXFP4 | Accelerated pass |
|---|---|---|---|---|---|---|---|
| amd | Depth-Anything-V2-Base | ok | ok | ok | ok | unsupported | yes |
| amd | Depth-Anything-V2-Large | ok | ok | ok | ok | unsupported | yes |
| amd | Distill-Any-Depth-Base | ok | unsupported | n/a | failed | n/a | no |
| amd | Distill-Any-Depth-Large | ok | ok | ok | ok | unsupported | yes |
| nvidia | DA3-BASE | ok | ok | ok | ok | unsupported | yes |
| nvidia | DA3-GIANT | ok | unsupported | unsupported | unsupported | unsupported | no |
| nvidia | DA3-LARGE | ok | ok | ok | ok | unsupported | yes |
| nvidia | DA3-SMALL | ok | ok | ok | ok | unsupported | yes |
| nvidia | DA3METRIC-LARGE | ok | ok | ok | ok | unsupported | yes |
| nvidia | DA3MONO-LARGE | ok | ok | ok | ok | unsupported | yes |
| nvidia | DA3NESTED-GIANT-LARGE | ok | failed | ok | ok | unsupported | no |
| nvidia | Depth-Anything-V2-Base | ok | ok | ok | ok | unsupported | yes |
| nvidia | Depth-Anything-V2-Large | ok | ok | ok | ok | unsupported | yes |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Base | ok | ok | ok | ok | unsupported | no |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Small | ok | ok | ok | ok | unsupported | no |
| nvidia | Distill-Any-Depth-Base | ok | ok | ok | ok | unsupported | yes |
| nvidia | Distill-Any-Depth-Large | ok | ok | ok | ok | unsupported | yes |
| nvidia | InfiniDepth-Base | ok | ok | ok | ok | unsupported | yes |
| nvidia | InfiniDepth-Large | ok | ok | ok | ok | unsupported | yes |
| nvidia | Video-Depth-Anything-Base | ok | unsupported | unsupported | unsupported | unsupported | no |
| nvidia | Video-Depth-Anything-Large | ok | ok | ok | ok | unsupported | yes |
| nvidia | Video-Depth-Anything-Small | ok | unsupported | unsupported | unsupported | unsupported | no |
| nvidia | ZipDepth-Base | ok | quality_failed | ok | ok | unsupported | no |

## Speed-order acceptance

Required order: `INT4 > INT8 > FP8 > FP16` using measured mean FPS.

| Platform | Model | FP16 FPS | FP8 FPS | INT8 FPS | INT4 FPS | Ordered |
|---|---|---:|---:|---:|---:|---|
| amd | Depth-Anything-V2-Base | 77.37 | 56.53 | 25.49 | 20.88 | no |
| amd | Depth-Anything-V2-Large | 32.59 | 22.23 | 8.06 | 6.77 | no |
| amd | Depth-Anything-V2-Small | 136.65 | 83.62 | 53.42 | 54.63 | no |
| amd | Distill-Any-Depth-Base | 75.77 | n/a | n/a | n/a | n/a |
| amd | Distill-Any-Depth-Large | 30.32 | 22.47 | 9.22 | 8.51 | no |
| amd | Distill-Any-Depth-Small | 133.60 | n/a | n/a | n/a | n/a |
| amd | InfiniDepth-Small | 62.78 | n/a | 19.04 | n/a | n/a |
| nvidia | DA3-BASE | 67.97 | 229.54 | 118.85 | 128.94 | no |
| nvidia | DA3-GIANT | 44.16 | n/a | n/a | n/a | n/a |
| nvidia | DA3-LARGE | 106.10 | 107.10 | 107.70 | 110.21 | yes |
| nvidia | DA3-SMALL | 82.49 | 81.85 | 77.49 | 80.02 | no |
| nvidia | DA3METRIC-LARGE | 119.12 | 119.93 | 124.75 | 121.30 | no |
| nvidia | DA3MONO-LARGE | 122.96 | 121.26 | 120.21 | 122.69 | no |
| nvidia | DA3NESTED-GIANT-LARGE | 44.45 | 44.92 | n/a | 45.57 | n/a |
| nvidia | Depth-Anything-V2-Base | 116.46 | 74.82 | 82.22 | 71.38 | no |
| nvidia | Depth-Anything-V2-Large | 119.19 | 120.26 | 111.16 | 109.56 | no |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Base | 184.89 | 62.44 | 86.08 | 59.10 | no |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Small | 86.22 | 162.70 | 200.74 | 88.34 | no |
| nvidia | Depth-Anything-V2-Small | 116.26 | 97.83 | 194.76 | 163.24 | no |
| nvidia | Distill-Any-Depth-Base | 100.60 | 47.27 | 53.20 | 134.39 | no |
| nvidia | Distill-Any-Depth-Large | 114.48 | 114.12 | 114.98 | 71.15 | no |
| nvidia | Distill-Any-Depth-Small | 98.06 | 191.74 | 257.10 | 85.70 | no |
| nvidia | InfiniDepth-Base | 103.16 | 104.34 | 102.19 | 103.42 | no |
| nvidia | InfiniDepth-Large | 77.53 | 78.45 | 76.88 | 78.52 | no |
| nvidia | InfiniDepth-Small | 136.21 | 143.14 | 135.29 | 142.11 | no |
| nvidia | InfiniDepth-SmallPlus | 138.07 | 137.48 | 135.76 | 146.91 | no |
| nvidia | Video-Depth-Anything-Base | 1405.90 | n/a | n/a | n/a | n/a |
| nvidia | Video-Depth-Anything-Large | 981.42 | 999.65 | 971.63 | 966.45 | no |
| nvidia | Video-Depth-Anything-Small | 1438.51 | n/a | n/a | n/a | n/a |
| nvidia | ZipDepth-Base | 139.11 | 280.07 | 91.43 | 108.84 | no |
| nvidia | ZipDepth-Small | 118.05 | 115.39 | 86.68 | 124.30 | no |

## Performance and validity

| Platform | Model | Precision | Status | FPS | FP16 FPS ratio | Mean ms | Median ms | P90 ms | P95 ms | P99 ms | Build/load ms | Peak VRAM MB | Spearman | NMAE | RMSE | Boundary F1 | NaN/Inf | Zeros |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nvidia | Distill-Any-Depth-Small | fp16 | ok | 98.06 | 1.00x | 10.20 | 10.70 | 11.53 | 11.94 | 16.36 | 391.6 | 22.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Distill-Any-Depth-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Distill-Any-Depth-Small | int8 | ok | 257.10 | 2.62x | 3.89 | 3.05 | 5.88 | 7.10 | 8.81 | 37537.3 | 585.3 | 0.9852 | 0.0196 | 0.0270 | 0.5187 | 0 | 0 |
| nvidia | Distill-Any-Depth-Small | fp8 | ok | 191.74 | 1.96x | 5.22 | 3.71 | 11.11 | 12.14 | 19.44 | 36156.1 | 22.6 | 0.9999 | 0.0004 | 0.0006 | 0.9962 | 0 | 0 |
| nvidia | Distill-Any-Depth-Small | nvfp4 | ok | 99.70 | 1.02x | 10.03 | 9.91 | 11.99 | 13.14 | 15.77 | 33717.7 | 22.6 | 0.9874 | 0.0477 | 0.0592 | 0.8788 | 0 | 0 |
| nvidia | Distill-Any-Depth-Small | int4 | ok | 85.70 | 0.87x | 11.67 | 12.34 | 14.11 | 17.18 | 22.67 | 34307.9 | 585.3 | 0.9999 | 0.0004 | 0.0006 | 0.9962 | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | fp16 | ok | 100.60 | 1.00x | 9.94 | 9.72 | 14.60 | 17.34 | 69.44 | 423.2 | 22.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | int8 | ok | 53.20 | 0.53x | 18.80 | 26.07 | 32.59 | 36.07 | 49.47 | 44803.3 | 585.3 | 0.9718 | 0.0264 | 0.0350 | 0.2076 | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | fp8 | ok | 47.27 | 0.47x | 21.16 | 21.65 | 24.82 | 28.40 | 36.44 | 39228.5 | 22.6 | 0.9999 | 0.0016 | 0.0024 | 0.9897 | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | nvfp4 | ok | 60.42 | 0.60x | 16.55 | 16.84 | 25.90 | 27.19 | 33.46 | 35974.8 | 33.4 | 0.9703 | 0.0442 | 0.0552 | 0.9206 | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | int4 | ok | 134.39 | 1.34x | 7.44 | 4.44 | 13.22 | 13.97 | 14.62 | 46351.3 | 585.3 | 0.9999 | 0.0005 | 0.0007 | 0.9937 | 0 | 0 |
| nvidia | Distill-Any-Depth-Large | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Distill-Any-Depth-Large | fp16 | ok | 114.48 | 1.00x | 8.74 | 8.83 | 9.28 | 9.36 | 9.87 | 675.0 | 22.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Distill-Any-Depth-Large | int8 | ok | 114.98 | 1.00x | 8.70 | 8.55 | 9.47 | 9.63 | 10.12 | 101495.2 | 585.3 | 0.9591 | 0.0375 | 0.0468 | 0.1607 | 0 | 0 |
| nvidia | Distill-Any-Depth-Large | fp8 | ok | 114.12 | 1.00x | 8.76 | 8.50 | 9.33 | 9.44 | 12.09 | 44561.1 | 22.6 | 1.0000 | 0.0002 | 0.0004 | 0.9978 | 0 | 0 |
| nvidia | Distill-Any-Depth-Large | nvfp4 | ok | 103.71 | 0.91x | 9.64 | 9.69 | 10.39 | 10.52 | 11.37 | 49902.1 | 51.3 | 0.9977 | 0.0137 | 0.0183 | 0.9493 | 0 | 0 |
| nvidia | Distill-Any-Depth-Large | int4 | ok | 71.15 | 0.62x | 14.05 | 9.47 | 26.60 | 29.64 | 30.44 | 85988.3 | 585.3 | 0.9974 | 0.0117 | 0.0162 | 0.9431 | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | fp16 | ok | 116.26 | 1.00x | 8.60 | 7.72 | 13.20 | 18.84 | 21.19 | 907.5 | 22.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | int8 | ok | 194.76 | 1.68x | 5.13 | 3.28 | 13.26 | 14.94 | 34.69 | 45875.7 | 585.3 | 0.9774 | 0.0265 | 0.0329 | 0.4753 | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | fp8 | ok | 97.83 | 0.84x | 10.22 | 10.19 | 11.55 | 11.80 | 12.96 | 34791.7 | 22.6 | 0.9995 | 0.0006 | 0.0010 | 0.9959 | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | nvfp4 | ok | 116.44 | 1.00x | 8.59 | 8.20 | 10.02 | 10.66 | 13.98 | 35480.7 | 22.6 | 0.9619 | 0.0303 | 0.0372 | 0.8745 | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | int4 | ok | 163.24 | 1.40x | 6.13 | 3.88 | 10.66 | 11.50 | 12.11 | 38283.0 | 585.3 | 0.9893 | 0.0424 | 0.0529 | 0.8622 | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | fp16 | ok | 116.46 | 1.00x | 8.59 | 5.13 | 20.01 | 20.61 | 24.89 | 621.7 | 22.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | int8 | ok | 82.22 | 0.71x | 12.16 | 11.84 | 13.00 | 13.63 | 15.98 | 48145.7 | 585.3 | 0.9095 | 0.0352 | 0.0456 | 0.1435 | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | fp8 | ok | 74.82 | 0.64x | 13.37 | 10.99 | 27.63 | 28.55 | 38.52 | 32361.8 | 22.6 | 0.9995 | 0.0007 | 0.0016 | 0.9879 | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | nvfp4 | ok | 96.11 | 0.83x | 10.40 | 8.18 | 19.22 | 21.02 | 43.74 | 37169.5 | 33.4 | 0.9684 | 0.0391 | 0.0510 | 0.9278 | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | int4 | ok | 71.38 | 0.61x | 14.01 | 13.51 | 20.85 | 28.49 | 38.76 | 45007.2 | 585.3 | 0.9780 | 0.0453 | 0.0628 | 0.9113 | 0 | 0 |
| nvidia | Depth-Anything-V2-Large | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Large | fp16 | ok | 119.19 | 1.00x | 8.39 | 8.21 | 9.10 | 9.15 | 9.29 | 728.4 | 22.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Large | int8 | ok | 111.16 | 0.93x | 9.00 | 8.93 | 9.93 | 10.42 | 11.73 | 126084.5 | 585.3 | 0.9332 | 0.0560 | 0.0705 | 0.1271 | 0 | 0 |
| nvidia | Depth-Anything-V2-Large | fp8 | ok | 120.26 | 1.01x | 8.32 | 8.24 | 8.52 | 8.97 | 10.21 | 51788.5 | 22.6 | 1.0000 | 0.0003 | 0.0005 | 0.9954 | 0 | 0 |
| nvidia | Depth-Anything-V2-Large | nvfp4 | ok | 104.55 | 0.88x | 9.56 | 9.48 | 10.31 | 10.57 | 11.34 | 55304.3 | 51.3 | 0.9975 | 0.0164 | 0.0222 | 0.9638 | 0 | 0 |
| nvidia | Depth-Anything-V2-Large | int4 | ok | 109.56 | 0.92x | 9.13 | 9.06 | 9.30 | 9.94 | 11.78 | 77197.7 | 585.3 | 0.9901 | 0.0211 | 0.0263 | 0.9390 | 0 | 0 |
| nvidia | InfiniDepth-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-Small | fp16 | ok | 136.21 | 1.00x | 7.34 | 7.25 | 7.88 | 8.04 | 8.11 | 447.8 | 22.4 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-Small | int8 | ok | 135.29 | 0.99x | 7.39 | 7.32 | 7.81 | 8.42 | 8.98 | 53883.3 | 585.0 | 0.9500 | 0.0370 | 0.0621 | 0.6513 | 0 | 0 |
| nvidia | InfiniDepth-Small | fp8 | ok | 143.14 | 1.05x | 6.99 | 7.04 | 8.01 | 8.21 | 10.49 | 35200.2 | 22.4 | 1.0000 | 0.0006 | 0.0011 | 0.9921 | 0 | 0 |
| nvidia | InfiniDepth-Small | nvfp4 | ok | 129.24 | 0.95x | 7.74 | 7.65 | 8.24 | 8.37 | 9.84 | 41668.4 | 22.4 | 0.9216 | 0.0953 | 0.1232 | 0.5925 | 0 | 0 |
| nvidia | InfiniDepth-Small | int4 | ok | 142.11 | 1.04x | 7.04 | 7.15 | 7.54 | 7.59 | 8.27 | 41753.5 | 585.0 | 1.0000 | 0.0006 | 0.0011 | 0.9917 | 0 | 0 |
| nvidia | InfiniDepth-SmallPlus | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-SmallPlus | fp16 | ok | 138.07 | 1.00x | 7.24 | 7.18 | 7.56 | 7.93 | 8.20 | 407.2 | 22.4 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-SmallPlus | int8 | ok | 135.76 | 0.98x | 7.37 | 7.31 | 7.75 | 8.21 | 8.38 | 1380.4 | 585.0 | 0.9828 | 0.0193 | 0.0350 | 0.8295 | 0 | 0 |
| nvidia | InfiniDepth-SmallPlus | fp8 | ok | 137.48 | 1.00x | 7.27 | 7.23 | 7.60 | 7.65 | 8.69 | 451.4 | 22.4 | 1.0000 | 0.0004 | 0.0006 | 0.9951 | 0 | 0 |
| nvidia | InfiniDepth-SmallPlus | nvfp4 | ok | 130.37 | 0.94x | 7.67 | 7.61 | 8.09 | 8.21 | 8.94 | 32008.9 | 22.4 | 0.9410 | 0.0331 | 0.0535 | 0.7638 | 0 | 0 |
| nvidia | InfiniDepth-SmallPlus | int4 | ok | 146.91 | 1.06x | 6.81 | 7.09 | 7.67 | 7.80 | 8.12 | 33588.4 | 585.0 | 0.9804 | 0.0275 | 0.0434 | 0.8583 | 0 | 0 |
| nvidia | InfiniDepth-Base | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-Base | fp16 | ok | 103.16 | 1.00x | 9.69 | 9.66 | 10.10 | 10.34 | 10.81 | 464.2 | 22.4 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-Base | int8 | ok | 102.19 | 0.99x | 9.79 | 9.78 | 10.36 | 10.61 | 12.21 | 66974.5 | 585.0 | 0.9533 | 0.0236 | 0.0503 | 0.7074 | 0 | 0 |
| nvidia | InfiniDepth-Base | fp8 | ok | 104.34 | 1.01x | 9.58 | 9.92 | 10.45 | 10.63 | 11.10 | 38263.8 | 22.4 | 1.0000 | 0.0003 | 0.0005 | 0.9947 | 0 | 0 |
| nvidia | InfiniDepth-Base | nvfp4 | ok | 99.10 | 0.96x | 10.09 | 10.04 | 10.53 | 10.82 | 11.60 | 41275.2 | 34.0 | 0.9836 | 0.0246 | 0.0367 | 0.8303 | 0 | 0 |
| nvidia | InfiniDepth-Base | int4 | ok | 103.42 | 1.00x | 9.67 | 9.63 | 10.03 | 10.38 | 10.92 | 48494.9 | 585.0 | 1.0000 | 0.0003 | 0.0006 | 0.9949 | 0 | 0 |
| nvidia | InfiniDepth-Large | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-Large | fp16 | ok | 77.53 | 1.00x | 12.90 | 12.99 | 13.44 | 13.48 | 14.18 | 733.5 | 22.4 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-Large | int8 | ok | 76.88 | 0.99x | 13.01 | 13.01 | 13.46 | 13.87 | 14.12 | 80257.9 | 585.0 | 0.9731 | 0.0153 | 0.0309 | 0.8083 | 0 | 0 |
| nvidia | InfiniDepth-Large | fp8 | ok | 78.45 | 1.01x | 12.75 | 12.69 | 13.14 | 13.50 | 14.59 | 52949.3 | 22.4 | 0.9962 | 0.0002 | 0.0003 | 0.9976 | 0 | 0 |
| nvidia | InfiniDepth-Large | nvfp4 | ok | 71.62 | 0.92x | 13.96 | 13.95 | 14.25 | 14.50 | 14.66 | 48407.7 | 50.9 | 0.9461 | 0.0124 | 0.0246 | 0.8676 | 0 | 0 |
| nvidia | InfiniDepth-Large | int4 | ok | 78.52 | 1.01x | 12.74 | 12.77 | 13.40 | 13.72 | 13.95 | 85348.0 | 585.0 | 0.9972 | 0.0000 | 0.0001 | 0.9985 | 0 | 0 |
| nvidia | ZipDepth-Base | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | ZipDepth-Base | fp16 | ok | 139.11 | 1.00x | 7.19 | 6.97 | 10.93 | 11.75 | 17.56 | 277.0 | 28.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | ZipDepth-Base | int8 | quality_failed | 91.43 | 0.66x | 10.94 | 10.65 | 14.13 | 15.53 | 36.69 | 27262.2 | 591.7 | 0.6301 | 0.3815 | 0.4492 | 0.2798 | 0 | 0 |
| nvidia | ZipDepth-Base | fp8 | ok | 280.07 | 2.01x | 3.57 | 2.95 | 5.82 | 6.68 | 7.48 | 17175.8 | 28.8 | 1.0000 | 0.0012 | 0.0016 | 0.9928 | 0 | 0 |
| nvidia | ZipDepth-Base | nvfp4 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 9.9 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | ZipDepth-Base | int4 | ok | 108.84 | 0.78x | 9.19 | 8.95 | 11.52 | 14.35 | 14.66 | 18357.0 | 591.7 | 1.0000 | 0.0010 | 0.0016 | 0.9936 | 0 | 0 |
| nvidia | ZipDepth-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | ZipDepth-Small | fp16 | ok | 118.05 | 1.00x | 8.47 | 7.59 | 12.60 | 14.90 | 15.88 | 317.2 | 28.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | ZipDepth-Small | int8 | quality_failed | 86.68 | 0.73x | 11.54 | 11.59 | 14.78 | 16.14 | 32.07 | 23147.5 | 591.7 | 0.4614 | 0.3079 | 0.3683 | 0.2060 | 0 | 0 |
| nvidia | ZipDepth-Small | fp8 | ok | 115.39 | 0.98x | 8.67 | 8.73 | 10.89 | 12.11 | 14.48 | 18540.4 | 28.8 | 1.0000 | 0.0010 | 0.0013 | 0.9919 | 0 | 0 |
| nvidia | ZipDepth-Small | nvfp4 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 9.9 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | ZipDepth-Small | int4 | ok | 124.30 | 1.05x | 8.04 | 7.51 | 10.17 | 10.93 | 13.12 | 18186.0 | 591.7 | 1.0000 | 0.0009 | 0.0012 | 0.9914 | 0 | 0 |
| nvidia | Video-Depth-Anything-Small | int8 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Small | fp8 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Small | nvfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Small | int4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Small | fp16 | ok | 1438.51 | 1.00x | 0.70 | 0.62 | 1.57 | 1.70 | 1.83 | 2295.1 | 61.2 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Base | int8 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Base | fp8 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Base | nvfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Base | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Base | int4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Base | fp16 | ok | 1405.90 | 1.00x | 0.71 | 0.46 | 1.47 | 1.55 | 1.75 | 2572.9 | 61.2 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Large | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Large | fp16 | ok | 981.42 | 1.00x | 1.02 | 1.01 | 1.08 | 1.11 | 1.20 | 2482.9 | 61.2 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Large | int8 | ok | 971.63 | 0.99x | 1.03 | 1.03 | 1.10 | 1.12 | 1.18 | 75153.1 | 585.3 | 0.9486 | 0.0674 | 0.1111 | 0.1530 | 0 | 0 |
| nvidia | Video-Depth-Anything-Large | fp8 | ok | 999.65 | 1.02x | 1.00 | 1.00 | 1.07 | 1.09 | 1.12 | 42808.0 | 61.2 | 1.0000 | 0.0005 | 0.0006 | 0.9947 | 0 | 0 |
| nvidia | Video-Depth-Anything-Large | nvfp4 | ok | 856.00 | 0.87x | 1.17 | 1.17 | 1.24 | 1.27 | 1.32 | 44943.4 | 60.4 | 0.9983 | 0.0102 | 0.0144 | 0.9470 | 0 | 0 |
| nvidia | Video-Depth-Anything-Large | int4 | ok | 966.45 | 0.98x | 1.03 | 1.03 | 1.10 | 1.13 | 1.23 | 72359.8 | 585.3 | 1.0000 | 0.0006 | 0.0008 | 0.9947 | 0 | 0 |
| nvidia | DA3-SMALL | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-SMALL | fp16 | ok | 82.49 | 1.00x | 12.12 | 12.12 | 15.55 | 17.34 | 21.27 | 707.8 | 22.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-SMALL | int8 | ok | 77.49 | 0.94x | 12.90 | 12.27 | 19.93 | 25.48 | 42.24 | 53081.5 | 585.3 | 0.9926 | 0.0366 | 0.0481 | 0.8926 | 0 | 0 |
| nvidia | DA3-SMALL | fp8 | ok | 81.85 | 0.99x | 12.22 | 11.72 | 13.79 | 14.94 | 25.78 | 40223.1 | 22.6 | 1.0000 | 0.0008 | 0.0010 | 0.9926 | 0 | 0 |
| nvidia | DA3-SMALL | nvfp4 | ok | 90.09 | 1.09x | 11.10 | 10.30 | 13.74 | 16.10 | 23.25 | 44267.7 | 22.6 | 0.9756 | 0.0804 | 0.1015 | 0.8564 | 0 | 0 |
| nvidia | DA3-SMALL | int4 | ok | 80.02 | 0.97x | 12.50 | 12.06 | 15.63 | 16.17 | 21.40 | 47654.3 | 585.3 | 1.0000 | 0.0008 | 0.0010 | 0.9918 | 0 | 0 |
| nvidia | DA3-BASE | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-BASE | fp16 | ok | 67.97 | 1.00x | 14.71 | 14.32 | 29.95 | 35.23 | 40.72 | 827.4 | 22.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-BASE | int8 | ok | 118.85 | 1.75x | 8.41 | 4.38 | 17.67 | 19.97 | 28.06 | 58771.2 | 585.3 | 0.9402 | 0.0363 | 0.0438 | 0.8249 | 0 | 0 |
| nvidia | DA3-BASE | fp8 | ok | 229.54 | 3.38x | 4.36 | 4.27 | 4.67 | 4.87 | 5.82 | 45169.0 | 22.6 | 1.0000 | 0.0004 | 0.0008 | 0.9873 | 0 | 0 |
| nvidia | DA3-BASE | nvfp4 | ok | 130.38 | 1.92x | 7.67 | 5.19 | 12.00 | 13.79 | 29.77 | 42837.3 | 34.0 | 0.9635 | 0.0759 | 0.1074 | 0.8543 | 0 | 0 |
| nvidia | DA3-BASE | int4 | ok | 128.94 | 1.90x | 7.76 | 4.24 | 13.76 | 14.77 | 62.12 | 57500.1 | 585.3 | 1.0000 | 0.0004 | 0.0008 | 0.9881 | 0 | 0 |
| nvidia | DA3-LARGE | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-LARGE | fp16 | ok | 106.10 | 1.00x | 9.42 | 9.43 | 9.65 | 10.36 | 10.75 | 1320.5 | 22.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-LARGE | int8 | ok | 107.70 | 1.02x | 9.28 | 9.29 | 9.72 | 10.02 | 10.07 | 98245.9 | 585.3 | 0.9828 | 0.0514 | 0.0679 | 0.8180 | 0 | 0 |
| nvidia | DA3-LARGE | fp8 | ok | 107.10 | 1.01x | 9.34 | 9.24 | 9.63 | 10.35 | 10.71 | 60209.5 | 22.6 | 0.9999 | 0.0004 | 0.0016 | 0.9894 | 0 | 0 |
| nvidia | DA3-LARGE | nvfp4 | ok | 100.12 | 0.94x | 9.99 | 9.91 | 10.51 | 10.77 | 11.47 | 51592.4 | 50.9 | 0.9906 | 0.0290 | 0.0398 | 0.9242 | 0 | 0 |
| nvidia | DA3-LARGE | int4 | ok | 110.21 | 1.04x | 9.07 | 9.02 | 9.53 | 9.65 | 9.87 | 89557.6 | 585.3 | 1.0000 | 0.0004 | 0.0015 | 0.9907 | 0 | 0 |
| nvidia | DA3-GIANT | int8 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-GIANT | fp8 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-GIANT | nvfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-GIANT | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-GIANT | int4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-GIANT | fp16 | ok | 44.16 | 1.00x | 22.65 | 22.60 | 23.11 | 23.35 | 24.03 | 1146.0 | 23.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3METRIC-LARGE | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3METRIC-LARGE | fp16 | ok | 119.12 | 1.00x | 8.39 | 8.36 | 8.75 | 8.87 | 9.06 | 792.5 | 23.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3METRIC-LARGE | int8 | ok | 124.75 | 1.05x | 8.02 | 7.90 | 8.26 | 8.57 | 9.21 | 70083.3 | 586.7 | 0.9919 | 0.0300 | 0.0405 | 0.8972 | 0 | 0 |
| nvidia | DA3METRIC-LARGE | fp8 | ok | 119.93 | 1.01x | 8.34 | 8.34 | 8.65 | 8.84 | 9.14 | 40781.7 | 23.3 | 1.0000 | 0.0006 | 0.0008 | 0.9979 | 0 | 0 |
| nvidia | DA3METRIC-LARGE | nvfp4 | ok | 80.75 | 0.68x | 12.38 | 9.42 | 24.38 | 27.73 | 29.10 | 39908.0 | 50.9 | 0.9970 | 0.0420 | 0.0524 | 0.9368 | 0 | 0 |
| nvidia | DA3METRIC-LARGE | int4 | ok | 121.30 | 1.02x | 8.24 | 8.16 | 8.56 | 9.11 | 10.58 | 78889.2 | 586.7 | 1.0000 | 0.0006 | 0.0009 | 0.9930 | 0 | 0 |
| nvidia | DA3NESTED-GIANT-LARGE | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3NESTED-GIANT-LARGE | fp16 | ok | 44.45 | 1.00x | 22.50 | 22.80 | 23.34 | 23.84 | 23.92 | 1285.2 | 23.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3NESTED-GIANT-LARGE | int8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 586.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3NESTED-GIANT-LARGE | fp8 | ok | 44.92 | 1.01x | 22.26 | 21.88 | 23.70 | 24.91 | 28.12 | 85604.2 | 23.6 | 1.0000 | 0.0018 | 0.0023 | 0.9896 | 0 | 0 |
| nvidia | DA3NESTED-GIANT-LARGE | nvfp4 | ok | 37.10 | 0.83x | 26.96 | 27.51 | 29.28 | 30.18 | 31.71 | 78740.9 | 131.9 | 0.9972 | 0.0155 | 0.0215 | 0.8849 | 0 | 0 |
| nvidia | DA3NESTED-GIANT-LARGE | int4 | ok | 45.57 | 1.03x | 21.95 | 21.63 | 23.32 | 23.38 | 24.35 | 160139.1 | 586.3 | 0.9999 | 0.0008 | 0.0019 | 0.9690 | 0 | 0 |
| nvidia | DA3MONO-LARGE | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3MONO-LARGE | fp16 | ok | 122.96 | 1.00x | 8.13 | 8.15 | 8.44 | 8.47 | 9.14 | 827.0 | 23.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3MONO-LARGE | int8 | ok | 120.21 | 0.98x | 8.32 | 8.35 | 8.78 | 8.94 | 9.22 | 69322.1 | 586.7 | 0.9795 | 0.0262 | 0.0517 | 0.8547 | 0 | 0 |
| nvidia | DA3MONO-LARGE | fp8 | ok | 121.26 | 0.99x | 8.25 | 8.18 | 8.61 | 9.28 | 9.69 | 41598.4 | 23.3 | 0.9998 | 0.0006 | 0.0011 | 0.9732 | 0 | 0 |
| nvidia | DA3MONO-LARGE | nvfp4 | ok | 83.02 | 0.68x | 12.04 | 9.77 | 24.88 | 27.77 | 28.77 | 40276.3 | 50.9 | 0.9888 | 0.0118 | 0.0211 | 0.9013 | 0 | 0 |
| nvidia | DA3MONO-LARGE | int4 | ok | 122.69 | 1.00x | 8.15 | 8.12 | 8.48 | 8.75 | 9.06 | 67394.9 | 586.7 | 0.9998 | 0.0006 | 0.0011 | 0.9742 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Small | fp16 | ok | 86.22 | 1.00x | 11.60 | 10.98 | 13.89 | 14.60 | 24.51 | 407.7 | 23.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Small | int8 | ok | 200.74 | 2.33x | 4.98 | 3.93 | 7.82 | 8.56 | 9.55 | 37619.0 | 586.7 | 0.9311 | 0.0415 | 0.0534 | 0.1985 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Small | fp8 | ok | 162.70 | 1.89x | 6.15 | 3.18 | 11.03 | 13.96 | 40.28 | 29493.7 | 23.3 | 0.9999 | 0.0014 | 0.0023 | 0.9553 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Small | nvfp4 | quality_failed | 97.51 | 1.13x | 10.26 | 9.63 | 12.72 | 13.33 | 28.66 | 26245.3 | 23.3 | 0.8201 | 0.0795 | 0.0996 | 0.6961 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Small | int4 | ok | 88.34 | 1.02x | 11.32 | 11.39 | 13.24 | 14.66 | 16.38 | 26458.9 | 586.7 | 0.9999 | 0.0014 | 0.0024 | 0.9540 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Base | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Base | fp16 | ok | 184.89 | 1.00x | 5.41 | 3.64 | 4.25 | 24.65 | 33.82 | 488.7 | 23.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Base | int8 | ok | 86.08 | 0.47x | 11.62 | 12.04 | 24.28 | 26.40 | 27.95 | 48818.5 | 586.7 | 0.9647 | 0.0575 | 0.0743 | 0.2282 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Base | fp8 | ok | 62.44 | 0.34x | 16.01 | 13.00 | 26.37 | 27.62 | 31.86 | 27380.3 | 23.3 | 1.0000 | 0.0013 | 0.0022 | 0.9637 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Base | nvfp4 | quality_failed | 101.31 | 0.55x | 9.87 | 8.47 | 18.66 | 21.23 | 35.42 | 29101.5 | 33.4 | 0.9595 | 0.1842 | 0.2259 | 0.6627 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Base | int4 | ok | 59.10 | 0.32x | 16.92 | 13.62 | 27.06 | 28.01 | 37.56 | 33294.3 | 586.7 | 1.0000 | 0.0011 | 0.0021 | 0.9677 | 0 | 0 |
| amd | Distill-Any-Depth-Small | fp16 | ok | 133.60 | 1.00x | 7.49 | 7.03 | 8.52 | 8.58 | 8.98 | 1301.9 | 12.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Small | int8 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Small | int4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Base | fp16 | ok | 75.77 | 1.00x | 13.20 | 12.84 | 14.59 | 14.94 | 15.06 | 1764.5 | 12.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Base | int8 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Base | int4 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 1.7 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Large | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Large | fp16 | ok | 30.32 | 1.00x | 32.99 | 32.68 | 33.04 | 33.16 | 39.43 | 4621.5 | 88.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Large | int8 | ok | 9.22 | 0.30x | 108.50 | 110.59 | 115.88 | 118.12 | 134.07 | 161471.2 | 652.2 | 0.9920 | 0.0123 | 0.0158 | 0.5281 | 0 | 0 |
| amd | Distill-Any-Depth-Large | fp8 | ok | 22.47 | 0.74x | 44.51 | 42.92 | 45.85 | 57.42 | 66.71 | 700962.0 | 652.2 | 0.9705 | 0.0742 | 0.1107 | 0.3184 | 0 | 0 |
| amd | Distill-Any-Depth-Large | int4 | ok | 8.51 | 0.28x | 117.49 | 113.26 | 137.52 | 137.69 | 155.70 | 158680.5 | 88.8 | 0.9990 | 0.0071 | 0.0102 | 0.9764 | 0 | 0 |
| amd | Depth-Anything-V2-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Small | fp16 | ok | 136.65 | 1.00x | 7.32 | 6.68 | 8.92 | 9.05 | 9.31 | 1797.2 | 88.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Small | int8 | ok | 53.42 | 0.39x | 18.72 | 18.61 | 19.79 | 21.20 | 22.17 | 83780.6 | 652.2 | 0.9933 | 0.0084 | 0.0135 | 0.8132 | 0 | 0 |
| amd | Depth-Anything-V2-Small | fp8 | ok | 83.62 | 0.61x | 11.96 | 11.49 | 14.26 | 14.80 | 15.03 | 309243.8 | 652.2 | 0.9737 | 0.0775 | 0.1033 | 0.3438 | 0 | 0 |
| amd | Depth-Anything-V2-Small | int4 | ok | 54.63 | 0.40x | 18.30 | 18.20 | 18.92 | 19.37 | 19.65 | 76637.2 | 88.8 | 0.9912 | 0.0227 | 0.0318 | 0.9056 | 0 | 0 |
| amd | Depth-Anything-V2-Base | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Base | fp16 | ok | 77.37 | 1.00x | 12.92 | 12.78 | 13.62 | 14.40 | 14.70 | 1812.4 | 88.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Base | int8 | ok | 25.49 | 0.33x | 39.22 | 38.91 | 39.98 | 40.20 | 44.75 | 87496.1 | 652.2 | 0.9792 | 0.0091 | 0.0133 | 0.7484 | 0 | 0 |
| amd | Depth-Anything-V2-Base | fp8 | ok | 56.53 | 0.73x | 17.69 | 16.78 | 19.91 | 20.25 | 21.17 | 352195.4 | 652.2 | 0.9439 | 0.0984 | 0.1405 | 0.2483 | 0 | 0 |
| amd | Depth-Anything-V2-Base | int4 | ok | 20.88 | 0.27x | 47.89 | 47.47 | 50.01 | 50.85 | 52.48 | 82642.7 | 88.8 | 0.9811 | 0.0107 | 0.0134 | 0.9520 | 0 | 0 |
| amd | Depth-Anything-V2-Large | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Large | fp16 | ok | 32.59 | 1.00x | 30.68 | 30.76 | 32.15 | 32.72 | 36.35 | 3678.7 | 88.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Large | int8 | ok | 8.06 | 0.25x | 124.09 | 123.22 | 125.51 | 129.11 | 135.35 | 154012.0 | 652.2 | 0.9905 | 0.0135 | 0.0174 | 0.4575 | 0 | 0 |
| amd | Depth-Anything-V2-Large | fp8 | ok | 22.23 | 0.68x | 44.98 | 45.11 | 45.57 | 48.48 | 49.95 | 705934.2 | 652.2 | 0.9557 | 0.0915 | 0.1279 | 0.2939 | 0 | 0 |
| amd | Depth-Anything-V2-Large | int4 | ok | 6.77 | 0.21x | 147.81 | 147.39 | 148.32 | 153.03 | 166.27 | 165668.2 | 88.8 | 0.9990 | 0.0070 | 0.0109 | 0.9766 | 0 | 0 |
| amd | InfiniDepth-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | InfiniDepth-Small | fp16 | ok | 62.78 | 1.00x | 15.93 | 14.90 | 19.01 | 19.16 | 19.36 | 1856.1 | 13.9 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | InfiniDepth-Small | int8 | quality_failed | 19.04 | 0.30x | 52.51 | 52.20 | 53.84 | 54.68 | 58.48 | 4129.8 | 575.9 | 0.0760 | 53698593.3781 | 63701623.6782 | 0.0000 | 0 | 0 |

## Fail-closed findings

- `nvidia/ZipDepth-Base/int8`: quality gate rejected the quantized output
- `nvidia/ZipDepth-Small/int8`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Outdoor-Small/nvfp4`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Outdoor-Base/nvfp4`: quality gate rejected the quantized output
- `amd/InfiniDepth-Small/int8`: quality gate rejected the quantized output
- `nvidia/Distill-Any-Depth-Small/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/Distill-Any-Depth-Base/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/Distill-Any-Depth-Large/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/Depth-Anything-V2-Small/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/Depth-Anything-V2-Base/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/Depth-Anything-V2-Large/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/InfiniDepth-Small/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/InfiniDepth-SmallPlus/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/InfiniDepth-Base/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/InfiniDepth-Large/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/ZipDepth-Base/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/ZipDepth-Small/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/Video-Depth-Anything-Small/int8`: tensorrt_native is disabled for model Video-Depth-Anything-Small.
- `nvidia/Video-Depth-Anything-Small/fp8`: tensorrt_native is disabled for model Video-Depth-Anything-Small.
- `nvidia/Video-Depth-Anything-Small/nvfp4`: tensorrt_native is disabled for model Video-Depth-Anything-Small.
- `nvidia/Video-Depth-Anything-Small/mxfp4`: tensorrt_native is disabled for model Video-Depth-Anything-Small.
- `nvidia/Video-Depth-Anything-Small/int4`: tensorrt_native is disabled for model Video-Depth-Anything-Small.
- `nvidia/Video-Depth-Anything-Base/int8`: tensorrt_native is disabled for model Video-Depth-Anything-Base.
- `nvidia/Video-Depth-Anything-Base/fp8`: tensorrt_native is disabled for model Video-Depth-Anything-Base.
- `nvidia/Video-Depth-Anything-Base/nvfp4`: tensorrt_native is disabled for model Video-Depth-Anything-Base.
- `nvidia/Video-Depth-Anything-Base/mxfp4`: tensorrt_native is disabled for model Video-Depth-Anything-Base.
- `nvidia/Video-Depth-Anything-Base/int4`: tensorrt_native is disabled for model Video-Depth-Anything-Base.
- `nvidia/Video-Depth-Anything-Large/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/DA3-SMALL/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/DA3-BASE/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/DA3-LARGE/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/DA3-GIANT/int8`: tensorrt_native is disabled for model DA3-GIANT.
- `nvidia/DA3-GIANT/fp8`: tensorrt_native is disabled for model DA3-GIANT.
- `nvidia/DA3-GIANT/nvfp4`: tensorrt_native is disabled for model DA3-GIANT.
- `nvidia/DA3-GIANT/mxfp4`: tensorrt_native is disabled for model DA3-GIANT.
- `nvidia/DA3-GIANT/int4`: tensorrt_native is disabled for model DA3-GIANT.
- `nvidia/DA3METRIC-LARGE/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/DA3NESTED-GIANT-LARGE/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/DA3MONO-LARGE/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/Depth-Anything-V2-Metric-Outdoor-Small/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `nvidia/Depth-Anything-V2-Metric-Outdoor-Base/mxfp4`: TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed.
- `amd/Distill-Any-Depth-Small/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization
- `amd/Distill-Any-Depth-Small/int8`: INT8 measured 134.83 FPS, not faster than FP16 157.18 FPS.
- `amd/Distill-Any-Depth-Small/int4`: INT4 measured 107.09 FPS, not faster than FP16 157.18 FPS.
- `amd/Distill-Any-Depth-Base/int8`: INT8 measured 61.74 FPS, not faster than FP16 83.50 FPS.
- `amd/Distill-Any-Depth-Large/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization
- `amd/Depth-Anything-V2-Small/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization
- `amd/Depth-Anything-V2-Base/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization
- `amd/Depth-Anything-V2-Large/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization
- `amd/InfiniDepth-Small/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization

## Depth map evidence

![FP16 versus quantized depth maps](depth_precision_contact_sheet.jpg)

## Evidence

- Per-model depth and diff maps: `visuals/<platform>/<model>/<long_edge>/`.
- Raw resumable state: `state-<platform>.json`.
- Machine-readable results: `results.json` and `results.csv`.
- NVIDIA INT8 uses symmetric Conv-only Q/DQ quantization; attention and normalization remain floating point.
- Deployment inference is GPU-only; CPU provider/output paths are rejected and are not benchmark passes.
- AMD INT4 and MXFP4 are weight-only MIGraphX storage formats. Activations and attention remain floating point; they are not reported as native INT4/FP4 tensor-core compute.
- AMD MXFP4 is exposed only when a GPU runtime probe proves that quantization is active and numerically distinct from the FP32 graph.
- Unsupported or unavailable models are represented explicitly and are not reported as passing.
