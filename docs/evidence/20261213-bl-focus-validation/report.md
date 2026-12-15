# GPU Precision Matrix Report

This report covers the registered Desktop2Stereo depth model matrix. The FP16 run is the reference baseline; accelerated modes are accepted only when their inference remains on the GPU, label the requested precision, and pass finite/zero/quality gates.

- Planned models per platform: nvidia=14, amd=14
- Run status: partial
- Available/unavailable/failed model entries: nvidia=14/0/0; amd=14/0/1
- Evaluated rows: 154 (quantized rows: 98)
- Quantized modes faster than FP16 and fully accepted: 2/98
- Rows with NaN/Inf/zero failures: 0
- Rows with explicit fallback errors: 0
- Deployed rows rejecting GPU-only inference: 0
- Unsupported requested rows: 0
- Rows with quality-gate failures: 44
- Base/Large, DA3, Video-Depth, and Metric acceptance models passed: 0/24
- Speed-order rows passing INT4 > INT8 > FP8 > FP16: 0/20
- Production quality gate: Spearman >= 0.98, normalized MAE <= 0.05, boundary F1 >= 0.85, high-frequency noise ratio <= 0.25 for FP8 and <= 0.35 for INT8/INT4/NVFP4; production speed requires >= 1.10x FP16 FPS and P95 latency <= 1.05x FP16.
- Benchmark protocol: nvidia warmup=10, iterations=50, temporal_frames=8; amd warmup=10, iterations=50, temporal_frames=8.

## Coverage

| Platform | Planned models | Available | Unavailable | Passed models | Failed models | Mode rows |
|---|---:|---:|---:|---:|---:|---:|
| nvidia | 14 | 14 | 0 | 14 | 0 | 84 |
| amd | 14 | 14 | 0 | 13 | 1 | 70 |

## Environment

| Platform | GPU | Architecture | Torch | Accelerator |
|---|---|---|---|---|
| nvidia | NVIDIA GeForce RTX 5070 Ti | sm_120 | 2.11.0+cu128 | 10.14.1.48.post1 |
| amd | AMD Radeon RX 9060 XT | gfx1200 | 2.11.0+rocm10.1.0a20260822 | 0.1.2 |

## Precision exposure

| Platform | Model | Exposed precision modes |
|---|---|---|
| nvidia | depth-anything-base | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | depth-anything-indoor-large | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | depth-anything-large | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | depth-anything-outdoor-large | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | DepthPro2-B | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | DepthPro2-L | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | DepthPro2-H | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | FlashDepth-L | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | FlashDepth-Full | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Metric-Video-Depth-Anything-Base | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Metric-Video-Depth-Anything-Large | FP32, FP16, INT8, FP8, NVFP4, INT4 |
| amd | depth-anything-base | FP32, FP16, INT8, FP8, INT4 |
| amd | depth-anything-indoor-large | FP32, FP16, INT8, FP8, INT4 |
| amd | depth-anything-large | FP32, FP16, INT8, FP8, INT4 |
| amd | depth-anything-outdoor-large | FP32, FP16, INT8, FP8, INT4 |
| amd | DepthPro2-B | FP32, FP16, INT8, FP8, INT4 |
| amd | DepthPro2-L | FP32, FP16, INT8, FP8, INT4 |
| amd | DepthPro2-H | FP32, FP16, INT8, FP8, INT4 |
| amd | FlashDepth-L | FP32, FP16, INT8, FP8, INT4 |
| amd | FlashDepth-Full | FP32, FP16, INT8, FP8, INT4 |
| amd | Depth-Anything-V2-Metric-Indoor-Base | FP32, FP16, INT8, FP8, INT4 |
| amd | Depth-Anything-V2-Metric-Indoor-Large | FP32, FP16, INT8, FP8, INT4 |
| amd | Depth-Anything-V2-Metric-Outdoor-Large | FP32, FP16, INT8, FP8, INT4 |
| amd | Metric-Video-Depth-Anything-Base | FP32, FP16, INT8, FP8, INT4 |
| amd | Metric-Video-Depth-Anything-Large | FP32, FP16, INT8, FP8, INT4 |

## Base/Large, DA3, Video-Depth, and Metric acceptance

A model passes this ledger only when FP16 and every exposed accelerated mode report `ok`; unsupported formats remain visible and do not count as a pass.

| Platform | Model | FP16 | INT8 | FP8 | NVFP4 | INT4 | Accelerated pass |
|---|---|---|---|---|---|---|---|
| amd | Depth-Anything-V2-Metric-Indoor-Base | ok | slower | quality_failed | n/a | slower | no |
| amd | Depth-Anything-V2-Metric-Indoor-Large | ok | slower | quality_failed | n/a | slower | no |
| amd | Depth-Anything-V2-Metric-Outdoor-Large | ok | slower | quality_failed | n/a | slower | no |
| amd | DepthPro2-B | failed | quality_failed | quality_failed | n/a | quality_failed | no |
| amd | DepthPro2-L | ok | quality_failed | quality_failed | n/a | slower | no |
| amd | FlashDepth-L | ok | slower | quality_failed | n/a | slower | no |
| amd | Metric-Video-Depth-Anything-Base | ok | failed | failed | n/a | failed | no |
| amd | Metric-Video-Depth-Anything-Large | ok | failed | failed | n/a | failed | no |
| amd | depth-anything-base | ok | slower | quality_failed | n/a | slower | no |
| amd | depth-anything-indoor-large | ok | slower | quality_failed | n/a | slower | no |
| amd | depth-anything-large | ok | slower | quality_failed | n/a | slower | no |
| amd | depth-anything-outdoor-large | ok | slower | quality_failed | n/a | slower | no |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | ok | quality_failed | quality_failed | slower | quality_failed | no |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | ok | quality_failed | quality_failed | quality_failed | quality_failed | no |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | ok | quality_failed | slower | slower | quality_failed | no |
| nvidia | DepthPro2-B | ok | failed | failed | quality_failed | quality_failed | no |
| nvidia | DepthPro2-L | failed | failed | failed | failed | failed | no |
| nvidia | FlashDepth-L | ok | quality_failed | rejected | slower | slower | no |
| nvidia | Metric-Video-Depth-Anything-Base | ok | quality_failed | quality_failed | quality_failed | quality_failed | no |
| nvidia | Metric-Video-Depth-Anything-Large | ok | failed | ok | slower | quality_failed | no |
| nvidia | depth-anything-base | ok | quality_failed | slower | slower | quality_failed | no |
| nvidia | depth-anything-indoor-large | ok | quality_failed | slower | slower | quality_failed | no |
| nvidia | depth-anything-large | ok | quality_failed | ok | slower | quality_failed | no |
| nvidia | depth-anything-outdoor-large | ok | quality_failed | slower | slower | quality_failed | no |

## Speed-order acceptance

Required order: `INT4 > INT8 > FP8 > FP16` using measured mean FPS.

| Platform | Model | FP16 FPS | FP8 FPS | INT8 FPS | INT4 FPS | Ordered |
|---|---|---:|---:|---:|---:|---|
| amd | Depth-Anything-V2-Metric-Indoor-Base | 69.52 | 53.24 | 53.28 | 21.17 | no |
| amd | Depth-Anything-V2-Metric-Indoor-Large | 30.01 | 23.63 | 18.67 | 9.33 | no |
| amd | Depth-Anything-V2-Metric-Outdoor-Large | 28.96 | 23.89 | 19.68 | 9.67 | no |
| amd | DepthPro2-B | n/a | 61.25 | 64.32 | 27.05 | n/a |
| amd | DepthPro2-H | n/a | n/a | n/a | n/a | n/a |
| amd | DepthPro2-L | 36.57 | 30.11 | 25.32 | 10.31 | no |
| amd | FlashDepth-Full | 222.11 | 193.55 | 239.21 | 80.18 | no |
| amd | FlashDepth-L | 210.62 | 185.83 | 154.42 | 72.20 | no |
| amd | Metric-Video-Depth-Anything-Base | 525.18 | n/a | n/a | n/a | n/a |
| amd | Metric-Video-Depth-Anything-Large | 185.13 | n/a | n/a | n/a | n/a |
| amd | depth-anything-base | 69.15 | 52.45 | 60.16 | 20.90 | no |
| amd | depth-anything-indoor-large | 29.68 | 23.99 | 19.62 | 9.69 | no |
| amd | depth-anything-large | 29.62 | 23.09 | 18.97 | 9.84 | no |
| amd | depth-anything-outdoor-large | 29.18 | 23.57 | 19.19 | 6.80 | no |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | 101.87 | 58.86 | 50.44 | 74.33 | no |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | 103.77 | 97.98 | 122.05 | 74.96 | no |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | 106.24 | 44.03 | 124.11 | 62.84 | no |
| nvidia | DepthPro2-B | 79.21 | n/a | n/a | 66.18 | n/a |
| nvidia | DepthPro2-H | 49.20 | n/a | n/a | 46.32 | n/a |
| nvidia | DepthPro2-L | n/a | n/a | n/a | n/a | n/a |
| nvidia | FlashDepth-Full | 829.19 | 904.57 | 829.50 | 738.40 | no |
| nvidia | FlashDepth-L | 871.27 | 993.70 | 972.29 | 827.37 | no |
| nvidia | Metric-Video-Depth-Anything-Base | 1237.23 | 1222.11 | 1248.90 | 1107.15 | no |
| nvidia | Metric-Video-Depth-Anything-Large | 775.50 | 877.35 | n/a | 733.63 | n/a |
| nvidia | depth-anything-base | 107.56 | 64.90 | 65.38 | 65.48 | no |
| nvidia | depth-anything-indoor-large | 110.30 | 75.06 | 124.09 | 41.79 | no |
| nvidia | depth-anything-large | 106.22 | 128.67 | 124.75 | 56.37 | no |
| nvidia | depth-anything-outdoor-large | 104.09 | 101.02 | 124.88 | 59.19 | no |

## Performance and validity

| Platform | Model | Precision | Status | FPS | FP16 FPS ratio | Mean ms | Median ms | P90 ms | P95 ms | P99 ms | Build/load ms | Artifact MB | Peak VRAM MB | Noise ratio | Spearman | NMAE | RMSE | Boundary F1 | NaN/Inf | Zeros |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nvidia | depth-anything-base | fp16 | ok | 107.56 | 1.00x | 9.30 | 10.32 | 14.40 | 15.54 | 23.57 | 350.0 | 189.3 | 252.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | depth-anything-base | fp32 | ok | 91.22 | 0.85x | 10.96 | 10.74 | 11.91 | 12.47 | 13.07 | 20535.6 | 373.2 | 492.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | depth-anything-base | int8 | quality_failed | 65.38 | 0.61x | 15.29 | 11.02 | 23.59 | 23.94 | 70.75 | 53423.9 | 110.3 | 1026.0 | 0.957 | 0.6874 | 0.3175 | 0.3600 | 0.1708 | 0 | 0 |
| nvidia | depth-anything-base | fp8 | ok | 64.90 | 0.60x | 15.41 | 14.08 | 19.87 | 20.35 | 21.22 | 48173.9 | 97.9 | 986.0 | 0.081 | 0.9968 | 0.0179 | 0.0277 | 0.9613 | 0 | 0 |
| nvidia | depth-anything-base | nvfp4 | ok | 58.16 | 0.54x | 17.19 | 15.57 | 22.66 | 23.80 | 37.10 | 23816.9 | 88.2 | 686.0 | 0.065 | 0.9960 | 0.0122 | 0.0191 | 0.9601 | 0 | 0 |
| nvidia | depth-anything-base | int4 | quality_failed | 65.48 | 0.61x | 15.27 | 13.86 | 21.97 | 22.29 | 24.09 | 22396.6 | 68.3 | 1006.0 | 0.369 | 0.8917 | 0.0978 | 0.1241 | 0.8149 | 0 | 0 |
| nvidia | depth-anything-indoor-large | fp16 | ok | 110.30 | 1.00x | 9.07 | 8.93 | 9.76 | 10.00 | 10.05 | 569.6 | 643.5 | 742.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | depth-anything-indoor-large | fp32 | ok | 34.11 | 0.31x | 29.31 | 29.28 | 29.97 | 30.33 | 30.99 | 30191.6 | 1277.9 | 1426.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | depth-anything-indoor-large | int8 | quality_failed | 124.09 | 1.12x | 8.06 | 7.90 | 8.65 | 8.79 | 9.09 | 140019.3 | 341.0 | 1294.0 | 1.044 | 0.8419 | 0.2150 | 0.2649 | 0.4664 | 0 | 0 |
| nvidia | depth-anything-indoor-large | fp8 | ok | 75.06 | 0.68x | 13.32 | 12.23 | 21.05 | 22.06 | 22.61 | 116953.5 | 328.2 | 1252.0 | 0.088 | 0.9900 | 0.0292 | 0.0418 | 0.9521 | 0 | 0 |
| nvidia | depth-anything-indoor-large | nvfp4 | ok | 80.64 | 0.73x | 12.40 | 9.92 | 23.23 | 25.41 | 42.27 | 32225.6 | 283.8 | 938.0 | 0.059 | 0.9968 | 0.0104 | 0.0140 | 0.9497 | 0 | 0 |
| nvidia | depth-anything-indoor-large | int4 | quality_failed | 41.79 | 0.38x | 23.93 | 23.45 | 28.07 | 33.01 | 70.74 | 44991.5 | 212.6 | 1228.0 | 0.303 | 0.9663 | 0.0867 | 0.1188 | 0.8598 | 0 | 0 |
| nvidia | depth-anything-large | fp16 | ok | 106.22 | 1.00x | 9.41 | 9.17 | 10.10 | 10.20 | 10.74 | 541.6 | 643.8 | 742.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | depth-anything-large | fp32 | ok | 34.58 | 0.33x | 28.92 | 28.93 | 29.44 | 29.78 | 30.19 | 27940.5 | 1277.9 | 1426.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | depth-anything-large | int8 | quality_failed | 124.75 | 1.17x | 8.02 | 7.85 | 8.60 | 8.74 | 9.34 | 114880.9 | 340.9 | 1294.0 | 0.788 | 0.8538 | 0.2290 | 0.2769 | 0.4335 | 0 | 0 |
| nvidia | depth-anything-large | fp8 | ok | 128.67 | 1.21x | 7.77 | 7.59 | 8.43 | 8.53 | 9.08 | 117475.7 | 328.2 | 1250.0 | 0.055 | 0.9890 | 0.0208 | 0.0305 | 0.9619 | 0 | 0 |
| nvidia | depth-anything-large | nvfp4 | ok | 98.11 | 0.92x | 10.19 | 9.91 | 10.89 | 11.22 | 11.36 | 32241.8 | 284.0 | 928.0 | 0.051 | 0.9927 | 0.0083 | 0.0165 | 0.9746 | 0 | 0 |
| nvidia | depth-anything-large | int4 | quality_failed | 56.37 | 0.53x | 17.74 | 20.25 | 26.48 | 27.24 | 28.73 | 46045.8 | 212.9 | 1230.0 | 0.257 | 0.9325 | 0.0700 | 0.0944 | 0.8901 | 0 | 0 |
| nvidia | depth-anything-outdoor-large | fp16 | ok | 104.09 | 1.00x | 9.61 | 9.36 | 10.28 | 11.21 | 11.29 | 550.9 | 643.8 | 742.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | depth-anything-outdoor-large | fp32 | ok | 34.47 | 0.33x | 29.01 | 28.98 | 29.87 | 30.07 | 30.13 | 29214.0 | 1277.9 | 1424.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | depth-anything-outdoor-large | int8 | quality_failed | 124.88 | 1.20x | 8.01 | 7.80 | 8.67 | 8.77 | 9.22 | 115883.0 | 340.9 | 1296.0 | 0.683 | 0.8454 | 0.1948 | 0.2311 | 0.4546 | 0 | 0 |
| nvidia | depth-anything-outdoor-large | fp8 | ok | 101.02 | 0.97x | 9.90 | 7.79 | 18.53 | 20.08 | 20.67 | 118496.6 | 328.2 | 1252.0 | 0.059 | 0.9953 | 0.0142 | 0.0218 | 0.9421 | 0 | 0 |
| nvidia | depth-anything-outdoor-large | nvfp4 | ok | 97.67 | 0.94x | 10.24 | 10.12 | 10.90 | 11.11 | 12.16 | 31837.6 | 283.8 | 926.0 | 0.083 | 0.9921 | 0.0106 | 0.0157 | 0.9532 | 0 | 0 |
| nvidia | depth-anything-outdoor-large | int4 | quality_failed | 59.19 | 0.57x | 16.89 | 15.72 | 26.41 | 27.92 | 28.97 | 40663.6 | 212.7 | 1228.0 | 0.427 | 0.8300 | 0.0574 | 0.0689 | 0.8068 | 0 | 0 |
| nvidia | DepthPro2-B | fp16 | ok | 79.21 | 1.00x | 12.63 | 11.95 | 20.30 | 23.94 | 25.64 | 442.3 | 190.1 | 248.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-B | fp32 | ok | 109.62 | 1.38x | 9.12 | 8.96 | 9.64 | 9.75 | 9.97 | 744.6 | 372.1 | 464.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-B | int8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 594.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-B | fp8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 588.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-B | nvfp4 | quality_failed | 60.98 | 0.77x | 16.40 | 14.61 | 21.07 | 24.70 | 59.36 | 46237.2 | 88.8 | 956.0 | 0.276 | 0.9123 | 0.0920 | 0.1173 | 0.7985 | 0 | 0 |
| nvidia | DepthPro2-B | int4 | quality_failed | 66.18 | 0.84x | 15.11 | 12.81 | 19.01 | 20.23 | 42.26 | 31160.9 | 68.8 | 728.0 | 0.574 | 0.7611 | 0.0931 | 0.1436 | 0.7205 | 0 | 0 |
| nvidia | DepthPro2-L | fp16 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 27036.8 | 644.8 | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-L | fp32 | ok | 43.35 | n/a | 23.07 | 23.11 | 23.59 | 24.14 | 24.70 | 1072.8 | 1278.2 | 1376.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-L | int8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 568.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-L | fp8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 568.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-L | nvfp4 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 384.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-L | int4 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 922.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-H | fp16 | ok | 49.20 | 1.00x | 20.33 | 20.36 | 21.01 | 21.60 | 22.36 | 839.7 | 1673.1 | 1732.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-H | fp32 | ok | 25.89 | 0.53x | 38.62 | 38.56 | 39.15 | 39.33 | 39.46 | 2094.5 | 3331.7 | 3426.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-H | int8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 568.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-H | fp8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 568.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DepthPro2-H | nvfp4 | ok | 44.19 | 0.90x | 22.63 | 22.75 | 23.15 | 23.40 | 24.15 | 45104.6 | 673.1 | 828.0 | 0.055 | 0.9982 | 0.0079 | 0.0121 | 0.9639 | 0 | 0 |
| nvidia | DepthPro2-H | int4 | quality_failed | 46.32 | 0.94x | 21.59 | 21.61 | 22.19 | 22.40 | 23.31 | 122193.4 | 475.2 | 1230.0 | 0.406 | 0.9716 | 0.0729 | 0.1167 | 0.8625 | 0 | 0 |
| nvidia | FlashDepth-L | fp16 | ok | 871.27 | 1.00x | 1.15 | 1.13 | 1.24 | 1.27 | 1.35 | 1908.8 | 643.5 | 782.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | FlashDepth-L | fp32 | ok | 332.74 | 0.38x | 3.01 | 3.00 | 3.09 | 3.11 | 3.19 | 2596.3 | 1277.8 | 1454.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | FlashDepth-L | int8 | quality_failed | 972.29 | 1.12x | 1.03 | 0.90 | 1.05 | 2.45 | 2.95 | 118531.9 | 340.9 | 1316.0 | 0.735 | 0.7517 | 0.1943 | 0.2202 | 0.6198 | 0 | 0 |
| nvidia | FlashDepth-L | fp8 | ok | 993.70 | 1.14x | 1.01 | 0.89 | 1.06 | 2.08 | 2.49 | 107789.1 | 328.1 | 1278.0 | 0.079 | 0.9963 | 0.0187 | 0.0242 | 0.8545 | 0 | 0 |
| nvidia | FlashDepth-L | nvfp4 | ok | 801.92 | 0.92x | 1.25 | 1.22 | 1.34 | 1.39 | 1.44 | 37093.9 | 283.4 | 970.0 | 0.037 | 0.9967 | 0.0161 | 0.0201 | 0.9584 | 0 | 0 |
| nvidia | FlashDepth-L | int4 | ok | 827.37 | 0.95x | 1.21 | 1.15 | 1.29 | 1.36 | 2.72 | 41991.1 | 212.5 | 1242.0 | 0.135 | 0.9924 | 0.0376 | 0.0454 | 0.9045 | 0 | 0 |
| nvidia | FlashDepth-Full | fp16 | ok | 829.19 | 1.00x | 1.21 | 1.19 | 1.30 | 1.34 | 1.40 | 1965.4 | 665.4 | 768.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | FlashDepth-Full | fp32 | ok | 342.40 | 0.41x | 2.92 | 2.92 | 3.01 | 3.03 | 3.11 | 2666.6 | 1314.3 | 1488.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | FlashDepth-Full | int8 | quality_failed | 829.50 | 1.00x | 1.21 | 1.08 | 1.25 | 2.46 | 2.88 | 147225.2 | 357.0 | 1248.0 | 0.301 | 0.8860 | 0.0568 | 0.0909 | 0.7585 | 0 | 0 |
| nvidia | FlashDepth-Full | fp8 | quality_failed | 904.57 | 1.09x | 1.11 | 0.98 | 1.17 | 2.18 | 2.63 | 139516.0 | 338.1 | 1236.0 | 0.142 | 0.9742 | 0.0245 | 0.0349 | 0.8893 | 0 | 0 |
| nvidia | FlashDepth-Full | nvfp4 | quality_failed | 728.17 | 0.88x | 1.37 | 1.36 | 1.48 | 1.52 | 1.59 | 35935.4 | 280.5 | 392.0 | 0.372 | 0.9285 | 0.0592 | 0.0915 | 0.8167 | 0 | 0 |
| nvidia | FlashDepth-Full | int4 | quality_failed | 738.40 | 0.89x | 1.35 | 1.29 | 1.43 | 1.50 | 2.71 | 47399.9 | 204.2 | 1092.0 | 0.468 | 0.9023 | 0.1126 | 0.1494 | 0.8166 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | fp16 | ok | 101.87 | 1.00x | 9.82 | 10.63 | 13.07 | 14.40 | 28.72 | 345.9 | 189.2 | 252.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | fp32 | ok | 91.98 | 0.90x | 10.87 | 10.77 | 11.52 | 11.64 | 12.09 | 20104.2 | 373.2 | 498.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | int8 | quality_failed | 50.44 | 0.50x | 19.83 | 18.40 | 24.78 | 25.44 | 26.81 | 53199.5 | 110.2 | 1026.0 | 1.231 | 0.0439 | 0.8262 | 0.9826 | 0.1677 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | fp8 | quality_failed | 58.86 | 0.58x | 16.99 | 14.63 | 20.85 | 40.07 | 74.71 | 48057.2 | 97.9 | 984.0 | 0.133 | 0.9771 | 0.0564 | 0.0719 | 0.8502 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | nvfp4 | ok | 71.55 | 0.70x | 13.98 | 13.61 | 21.25 | 24.67 | 28.20 | 23948.0 | 88.2 | 690.0 | 0.067 | 0.9838 | 0.0223 | 0.0285 | 0.9540 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | int4 | quality_failed | 74.33 | 0.73x | 13.45 | 13.09 | 19.03 | 22.07 | 35.53 | 22201.2 | 68.2 | 1006.0 | 0.446 | 0.8848 | 0.3360 | 0.4489 | 0.7527 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | fp16 | ok | 103.77 | 1.00x | 9.64 | 9.50 | 10.21 | 10.96 | 11.33 | 553.8 | 643.5 | 742.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | fp32 | ok | 34.70 | 0.33x | 28.82 | 28.93 | 29.33 | 29.88 | 30.40 | 30487.9 | 1278.0 | 1426.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | int8 | quality_failed | 122.05 | 1.18x | 8.19 | 7.90 | 9.01 | 9.21 | 9.74 | 121982.4 | 341.0 | 1294.0 | 1.443 | 0.2513 | 0.2839 | 0.3452 | 0.1909 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | fp8 | quality_failed | 97.98 | 0.94x | 10.21 | 7.72 | 16.91 | 22.36 | 34.59 | 118176.5 | 328.1 | 1260.0 | 0.108 | 0.9799 | 0.0215 | 0.0291 | 0.7835 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | nvfp4 | quality_failed | 96.53 | 0.93x | 10.36 | 10.14 | 11.00 | 11.17 | 11.31 | 32530.2 | 283.7 | 942.0 | 0.085 | 0.9349 | 0.0331 | 0.0416 | 0.9581 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | int4 | quality_failed | 74.96 | 0.72x | 13.34 | 10.31 | 24.11 | 24.89 | 28.07 | 42716.2 | 212.5 | 1230.0 | 0.239 | 0.6876 | 0.0621 | 0.0780 | 0.8739 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | fp16 | ok | 106.24 | 1.00x | 9.41 | 9.41 | 9.88 | 10.29 | 11.07 | 537.3 | 643.5 | 742.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | fp32 | ok | 34.65 | 0.33x | 28.86 | 28.87 | 29.26 | 29.77 | 32.18 | 29658.9 | 1277.9 | 1424.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | int8 | quality_failed | 124.11 | 1.17x | 8.06 | 7.88 | 8.60 | 8.84 | 9.04 | 145465.3 | 340.9 | 1296.0 | 0.523 | 0.7754 | 0.1771 | 0.2101 | 0.5826 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | fp8 | ok | 44.03 | 0.41x | 22.71 | 22.51 | 25.96 | 29.42 | 45.27 | 120057.5 | 328.1 | 1262.0 | 0.072 | 0.9891 | 0.0159 | 0.0208 | 0.9070 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | nvfp4 | ok | 93.50 | 0.88x | 10.69 | 10.74 | 11.09 | 11.46 | 11.91 | 31956.7 | 283.8 | 946.0 | 0.042 | 0.9929 | 0.0145 | 0.0171 | 0.9529 | 0 | 0 |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | int4 | quality_failed | 62.84 | 0.59x | 15.91 | 10.54 | 25.73 | 27.99 | 30.28 | 40412.6 | 212.5 | 1228.0 | 0.160 | 0.9156 | 0.0816 | 0.0998 | 0.8698 | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Base | fp16 | ok | 1237.23 | 1.00x | 0.81 | 0.64 | 1.56 | 1.79 | 2.00 | 1835.2 | 226.7 | 322.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Base | fp32 | ok | 724.93 | 0.59x | 1.38 | 1.37 | 1.53 | 1.56 | 1.65 | 28887.4 | 439.0 | 606.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Base | int8 | quality_failed | 1248.90 | 1.01x | 0.80 | 0.69 | 1.31 | 1.40 | 1.62 | 84928.7 | 129.1 | 1028.0 | 2.278 | 0.2243 | 0.3571 | 0.4423 | 0.2066 | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Base | fp8 | quality_failed | 1222.11 | 0.99x | 0.82 | 0.64 | 1.33 | 1.54 | 1.80 | 68901.8 | 115.3 | 1014.0 | 0.164 | 0.9619 | 0.0536 | 0.0665 | 0.8330 | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Base | nvfp4 | quality_failed | 1079.57 | 0.87x | 0.93 | 0.77 | 1.44 | 1.57 | 1.90 | 48883.3 | 106.3 | 766.0 | 0.204 | 0.9439 | 0.0760 | 0.0972 | 0.8707 | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Base | int4 | quality_failed | 1107.15 | 0.89x | 0.90 | 0.72 | 1.33 | 1.55 | 2.74 | 47742.0 | 80.8 | 1064.0 | 0.425 | 0.6005 | 0.1937 | 0.2287 | 0.5846 | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Large | fp16 | ok | 775.50 | 1.00x | 1.29 | 1.27 | 1.38 | 1.40 | 1.48 | 2153.2 | 745.2 | 880.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Large | fp32 | ok | 298.74 | 0.39x | 3.35 | 3.34 | 3.42 | 3.45 | 3.51 | 42812.6 | 1466.0 | 1680.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Large | int8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 1324.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Large | fp8 | ok | 877.35 | 1.13x | 1.14 | 1.05 | 1.21 | 1.35 | 2.75 | 141843.3 | 376.2 | 1292.0 | 0.113 | 0.9946 | 0.0201 | 0.0262 | 0.8743 | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Large | nvfp4 | ok | 700.69 | 0.90x | 1.43 | 1.42 | 1.53 | 1.56 | 1.62 | 56344.6 | 330.6 | 1044.0 | 0.082 | 0.9961 | 0.0225 | 0.0294 | 0.9474 | 0 | 0 |
| nvidia | Metric-Video-Depth-Anything-Large | int4 | quality_failed | 733.63 | 0.95x | 1.36 | 1.35 | 1.45 | 1.49 | 1.53 | 74133.5 | 243.4 | 1360.0 | 0.215 | 0.9514 | 0.0767 | 0.0966 | 0.8898 | 0 | 0 |
| amd | depth-anything-base | fp16 | ok | 69.15 | 1.00x | 14.46 | 14.39 | 14.74 | 15.13 | 16.29 | 1559.4 | 315.4 | 421.4 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | depth-anything-base | fp32 | ok | 22.79 | 0.33x | 43.87 | 43.83 | 44.31 | 44.41 | 45.03 | 2539.4 | 629.6 | 779.8 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | depth-anything-base | int8 | ok | 60.16 | 0.87x | 16.62 | 16.50 | 17.03 | 18.13 | 19.54 | 76281.8 | 397.6 | 1328.8 | 0.024 | 0.9972 | 0.0033 | 0.0047 | 0.9867 | 0 | 0 |
| amd | depth-anything-base | fp8 | quality_failed | 52.45 | 0.76x | 19.07 | 18.98 | 19.49 | 20.01 | 20.40 | 223594.9 | 357.2 | 908.4 | 0.297 | 0.9902 | 0.1310 | 0.1923 | 0.6923 | 0 | 0 |
| amd | depth-anything-base | int4 | ok | 20.90 | 0.30x | 47.84 | 47.77 | 48.67 | 48.99 | 49.39 | 76515.8 | 448.3 | 479.6 | 0.057 | 0.9973 | 0.0089 | 0.0142 | 0.9643 | 0 | 0 |
| amd | depth-anything-indoor-large | fp16 | ok | 29.68 | 1.00x | 33.70 | 33.68 | 34.05 | 34.20 | 34.56 | 3220.3 | 979.0 | 1294.3 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | depth-anything-indoor-large | fp32 | ok | 8.60 | 0.29x | 116.30 | 125.64 | 127.33 | 127.58 | 127.70 | 6972.6 | 1967.1 | 2199.9 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | depth-anything-indoor-large | int8 | ok | 19.62 | 0.66x | 50.98 | 50.89 | 51.51 | 51.75 | 51.95 | 141070.3 | 1140.2 | 2357.9 | 0.020 | 0.9972 | 0.0025 | 0.0039 | 0.9879 | 0 | 0 |
| amd | depth-anything-indoor-large | fp8 | quality_failed | 23.99 | 0.81x | 41.69 | 41.58 | 42.11 | 42.87 | 43.13 | 436770.8 | 1014.1 | 1644.1 | 0.284 | 0.9824 | 0.0999 | 0.1364 | 0.8350 | 0 | 0 |
| amd | depth-anything-indoor-large | int4 | ok | 9.69 | 0.33x | 103.19 | 103.12 | 103.82 | 104.12 | 105.12 | 138898.3 | 1322.3 | 1550.2 | 0.034 | 0.9962 | 0.0073 | 0.0105 | 0.9700 | 0 | 0 |
| amd | depth-anything-large | fp16 | ok | 29.62 | 1.00x | 33.76 | 33.71 | 34.25 | 34.66 | 34.76 | 3285.3 | 979.1 | 1292.1 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | depth-anything-large | fp32 | ok | 9.53 | 0.32x | 104.95 | 102.05 | 125.68 | 127.42 | 128.20 | 6023.9 | 1967.0 | 2203.8 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | depth-anything-large | int8 | ok | 18.97 | 0.64x | 52.71 | 52.67 | 53.21 | 53.64 | 54.37 | 140584.9 | 1140.2 | 2355.7 | 0.019 | 0.9932 | 0.0032 | 0.0040 | 0.9900 | 0 | 0 |
| amd | depth-anything-large | fp8 | quality_failed | 23.09 | 0.78x | 43.30 | 43.28 | 43.97 | 44.12 | 44.69 | 467799.5 | 1013.3 | 1647.1 | 0.267 | 0.9800 | 0.1270 | 0.1868 | 0.6672 | 0 | 0 |
| amd | depth-anything-large | int4 | ok | 9.84 | 0.33x | 101.63 | 100.38 | 105.52 | 109.12 | 114.52 | 137798.7 | 1322.4 | 1553.3 | 0.052 | 0.9977 | 0.0053 | 0.0102 | 0.9770 | 0 | 0 |
| amd | depth-anything-outdoor-large | fp16 | ok | 29.18 | 1.00x | 34.27 | 34.33 | 34.62 | 34.65 | 35.38 | 3201.4 | 979.1 | 1290.1 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | depth-anything-outdoor-large | fp32 | ok | 10.72 | 0.37x | 93.28 | 93.17 | 93.96 | 94.45 | 95.25 | 6187.2 | 1967.0 | 2203.8 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | depth-anything-outdoor-large | int8 | ok | 19.19 | 0.66x | 52.10 | 51.92 | 53.10 | 53.51 | 55.78 | 139869.0 | 1140.0 | 2353.6 | 0.031 | 0.9992 | 0.0031 | 0.0052 | 0.9792 | 0 | 0 |
| amd | depth-anything-outdoor-large | fp8 | quality_failed | 23.57 | 0.81x | 42.42 | 42.41 | 42.74 | 43.21 | 43.58 | 484755.4 | 1013.4 | 1645.4 | 0.401 | 0.9459 | 0.1667 | 0.2094 | 0.7561 | 0 | 0 |
| amd | depth-anything-outdoor-large | int4 | ok | 6.80 | 0.23x | 146.99 | 146.78 | 148.77 | 149.25 | 150.00 | 148858.9 | 1322.5 | 1554.6 | 0.047 | 0.9990 | 0.0115 | 0.0129 | 0.9698 | 0 | 0 |
| amd | DepthPro2-B | fp16 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 332.6 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | DepthPro2-B | fp32 | ok | 27.98 | n/a | 35.74 | 35.71 | 36.18 | 36.81 | 37.21 | 13198.9 | 550.0 | 714.4 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | DepthPro2-B | int8 | quality_failed | 64.32 | n/a | 15.55 | 15.12 | 18.07 | 18.40 | 19.31 | 88325.6 | 333.8 | 946.9 | 0.905 | -0.3958 | 0.4727 | 0.5846 | 0.1352 | 0 | 0 |
| amd | DepthPro2-B | fp8 | quality_failed | 61.25 | n/a | 16.33 | 16.19 | 16.52 | 16.93 | 19.67 | 279653.1 | 294.9 | 751.2 | 0.209 | 0.9857 | 0.0811 | 0.1080 | 0.9046 | 0 | 0 |
| amd | DepthPro2-B | int4 | quality_failed | 27.05 | n/a | 36.97 | 36.87 | 37.59 | 37.93 | 38.63 | 76638.3 | 369.1 | 477.2 | 0.075 | 0.9749 | 0.0259 | 0.0380 | 0.9579 | 0 | 0 |
| amd | DepthPro2-L | fp16 | ok | 36.57 | 1.00x | 27.34 | 27.31 | 27.83 | 28.09 | 28.54 | 5851.7 | n/a | 1035.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | DepthPro2-L | fp32 | ok | 10.46 | 0.29x | 95.65 | 95.61 | 96.23 | 96.61 | 97.03 | 9604.8 | n/a | 2039.8 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | DepthPro2-L | int8 | quality_failed | 25.32 | 0.69x | 39.50 | 39.45 | 39.94 | 40.24 | 40.80 | 143624.3 | n/a | 1683.4 | 0.061 | 0.7474 | 0.0064 | 0.0110 | 0.9488 | 0 | 0 |
| amd | DepthPro2-L | fp8 | quality_failed | 30.11 | 0.82x | 33.21 | 33.06 | 33.59 | 33.90 | 37.38 | 499690.5 | n/a | 1496.5 | 0.148 | 0.9475 | 0.0161 | 0.0359 | 0.8950 | 0 | 0 |
| amd | DepthPro2-L | int4 | ok | 10.31 | 0.28x | 96.97 | 96.02 | 101.34 | 101.63 | 101.77 | 152144.8 | n/a | 1421.9 | 0.093 | 0.9883 | 0.0073 | 0.0152 | 0.9475 | 0 | 0 |
| amd | DepthPro2-H | fp16 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 1.7 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | DepthPro2-H | fp32 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 1.7 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | DepthPro2-H | int8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 1.7 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | DepthPro2-H | fp8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | DepthPro2-H | int4 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.0 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | FlashDepth-L | fp16 | ok | 210.62 | 1.00x | 4.75 | 4.74 | 5.07 | 5.20 | 5.29 | 5723.1 | 979.2 | 1350.1 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | FlashDepth-L | fp32 | ok | 78.35 | 0.37x | 12.76 | 12.12 | 15.85 | 16.22 | 16.36 | 9176.3 | 1967.1 | 2251.8 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | FlashDepth-L | int8 | ok | 154.42 | 0.73x | 6.48 | 6.42 | 6.78 | 6.88 | 7.02 | 171760.7 | 1137.3 | 2349.8 | 0.058 | 0.9938 | 0.0066 | 0.0106 | 0.9734 | 0 | 0 |
| amd | FlashDepth-L | fp8 | quality_failed | 185.83 | 0.88x | 5.38 | 5.29 | 5.75 | 5.85 | 5.99 | 510531.6 | 1013.9 | 1645.8 | 0.213 | 0.9829 | 0.0631 | 0.0770 | 0.7829 | 0 | 0 |
| amd | FlashDepth-L | int4 | ok | 72.20 | 0.34x | 13.85 | 12.34 | 19.05 | 19.30 | 19.75 | 168094.0 | 1322.4 | 1588.9 | 0.036 | 0.9966 | 0.0066 | 0.0093 | 0.9725 | 0 | 0 |
| amd | FlashDepth-Full | fp16 | ok | 222.11 | 1.00x | 4.50 | 4.45 | 4.80 | 4.88 | 4.96 | 6547.8 | 1052.2 | 1208.8 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | FlashDepth-Full | fp32 | ok | 83.22 | 0.37x | 12.02 | 11.48 | 15.38 | 15.65 | 16.01 | 210913.4 | 2112.0 | 2614.2 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | FlashDepth-Full | int8 | ok | 239.21 | 1.08x | 4.18 | 4.14 | 4.52 | 4.63 | 4.79 | 208849.6 | 1084.1 | 1973.0 | 0.083 | 0.9892 | 0.0292 | 0.0458 | 0.9011 | 0 | 0 |
| amd | FlashDepth-Full | fp8 | quality_failed | 193.55 | 0.87x | 5.17 | 5.15 | 5.49 | 5.63 | 5.74 | 767696.4 | 1130.0 | 1847.6 | 0.331 | 0.9340 | 0.0654 | 0.0949 | 0.7326 | 0 | 0 |
| amd | FlashDepth-Full | int4 | ok | 80.18 | 0.36x | 12.47 | 11.49 | 16.25 | 17.23 | 17.58 | 201484.2 | 1421.9 | 1730.4 | 0.182 | 0.9827 | 0.0258 | 0.0430 | 0.8815 | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Indoor-Base | fp16 | ok | 69.52 | 1.00x | 14.38 | 14.28 | 14.67 | 15.34 | 15.45 | 1610.4 | 315.6 | 420.9 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Indoor-Base | fp32 | ok | 20.05 | 0.29x | 49.88 | 49.93 | 50.28 | 50.49 | 51.08 | 2507.6 | 629.6 | 768.6 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Indoor-Base | int8 | ok | 53.28 | 0.77x | 18.77 | 18.72 | 19.00 | 19.67 | 21.58 | 76112.2 | 385.4 | 1330.4 | 0.039 | 0.9985 | 0.0073 | 0.0104 | 0.9754 | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Indoor-Base | fp8 | quality_failed | 53.24 | 0.77x | 18.78 | 18.67 | 19.45 | 20.21 | 21.06 | 221492.9 | 357.1 | 899.1 | 0.181 | 0.9677 | 0.0715 | 0.0983 | 0.7102 | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Indoor-Base | int4 | ok | 21.17 | 0.30x | 47.24 | 47.23 | 47.61 | 47.79 | 48.72 | 77891.9 | 448.4 | 468.4 | 0.064 | 0.9895 | 0.0147 | 0.0218 | 0.9460 | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Indoor-Large | fp16 | ok | 30.01 | 1.00x | 33.33 | 33.37 | 33.90 | 34.07 | 34.39 | 3356.7 | 979.2 | 1358.3 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Indoor-Large | fp32 | ok | 8.96 | 0.30x | 111.58 | 101.54 | 138.39 | 139.16 | 139.30 | 5949.1 | 1966.8 | 2199.9 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Indoor-Large | int8 | ok | 18.67 | 0.62x | 53.56 | 53.56 | 53.93 | 54.02 | 54.30 | 139640.9 | 1137.2 | 2423.3 | 0.112 | 0.9942 | 0.0251 | 0.0305 | 0.8666 | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Indoor-Large | fp8 | quality_failed | 23.63 | 0.79x | 42.31 | 42.17 | 43.28 | 43.88 | 44.44 | 441737.2 | 1014.2 | 1705.7 | 0.379 | 0.9354 | 0.0779 | 0.1014 | 0.5288 | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Indoor-Large | int4 | ok | 9.33 | 0.31x | 107.21 | 100.68 | 131.23 | 137.70 | 138.36 | 140214.0 | 1322.4 | 1615.9 | 0.029 | 0.9943 | 0.0121 | 0.0149 | 0.9682 | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Outdoor-Large | fp16 | ok | 28.96 | 1.00x | 34.53 | 34.54 | 34.98 | 35.05 | 36.29 | 3146.2 | 978.8 | 1294.3 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Outdoor-Large | fp32 | ok | 9.60 | 0.33x | 104.12 | 103.18 | 113.90 | 124.23 | 127.56 | 6109.5 | 1966.9 | 2199.9 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Outdoor-Large | int8 | ok | 19.68 | 0.68x | 50.82 | 50.74 | 51.15 | 51.60 | 52.88 | 142092.2 | 1140.2 | 2359.3 | 0.031 | 0.9993 | 0.0052 | 0.0066 | 0.9751 | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Outdoor-Large | fp8 | quality_failed | 23.89 | 0.82x | 41.86 | 41.90 | 42.18 | 42.29 | 42.50 | 440717.3 | 1013.3 | 1640.2 | 0.169 | 0.9804 | 0.0426 | 0.0543 | 0.8384 | 0 | 0 |
| amd | Depth-Anything-V2-Metric-Outdoor-Large | int4 | ok | 9.67 | 0.33x | 103.46 | 101.58 | 109.09 | 115.36 | 121.76 | 140590.2 | 1322.5 | 1550.2 | 0.033 | 0.9952 | 0.0141 | 0.0168 | 0.9697 | 0 | 0 |
| amd | Metric-Video-Depth-Anything-Base | fp16 | ok | 525.18 | 1.00x | 1.90 | 1.84 | 2.31 | 2.39 | 2.48 | 3851.8 | 385.2 | 439.8 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Metric-Video-Depth-Anything-Base | fp32 | ok | 164.20 | 0.31x | 6.09 | 5.98 | 6.32 | 6.44 | 8.49 | 162815.9 | 779.4 | 886.8 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Metric-Video-Depth-Anything-Base | int8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 3.5 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Metric-Video-Depth-Anything-Base | fp8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 3.5 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Metric-Video-Depth-Anything-Base | int4 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 3.5 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Metric-Video-Depth-Anything-Large | fp16 | ok | 185.13 | 1.00x | 5.40 | 5.35 | 5.67 | 5.77 | 5.88 | 5803.9 | 1149.9 | 1501.4 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Metric-Video-Depth-Anything-Large | fp32 | ok | 77.90 | 0.42x | 12.84 | 11.82 | 15.87 | 16.00 | 16.44 | 204854.2 | 2315.8 | 2699.6 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Metric-Video-Depth-Anything-Large | int8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 3.5 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Metric-Video-Depth-Anything-Large | fp8 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 3.5 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Metric-Video-Depth-Anything-Large | int4 | failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 3.5 | n/a | n/a | n/a | n/a | n/a | 0 | 0 |

## Fail-closed findings

- `nvidia/depth-anything-base/int8`: quality gate rejected the quantized output
- `nvidia/depth-anything-base/int4`: quality gate rejected the quantized output
- `nvidia/depth-anything-indoor-large/int8`: quality gate rejected the quantized output
- `nvidia/depth-anything-indoor-large/int4`: quality gate rejected the quantized output
- `nvidia/depth-anything-large/int8`: quality gate rejected the quantized output
- `nvidia/depth-anything-large/int4`: quality gate rejected the quantized output
- `nvidia/depth-anything-outdoor-large/int8`: quality gate rejected the quantized output
- `nvidia/depth-anything-outdoor-large/int4`: quality gate rejected the quantized output
- `nvidia/DepthPro2-B/nvfp4`: quality gate rejected the quantized output
- `nvidia/DepthPro2-B/int4`: quality gate rejected the quantized output
- `nvidia/DepthPro2-H/int4`: quality gate rejected the quantized output
- `nvidia/FlashDepth-L/int8`: quality gate rejected the quantized output
- `nvidia/FlashDepth-Full/int8`: quality gate rejected the quantized output
- `nvidia/FlashDepth-Full/fp8`: quality gate rejected the quantized output
- `nvidia/FlashDepth-Full/nvfp4`: quality gate rejected the quantized output
- `nvidia/FlashDepth-Full/int4`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Indoor-Base/int8`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Indoor-Base/fp8`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Indoor-Base/int4`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Indoor-Large/int8`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Indoor-Large/fp8`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Indoor-Large/nvfp4`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Indoor-Large/int4`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Outdoor-Large/int8`: quality gate rejected the quantized output
- `nvidia/Depth-Anything-V2-Metric-Outdoor-Large/int4`: quality gate rejected the quantized output
- `nvidia/Metric-Video-Depth-Anything-Base/int8`: quality gate rejected the quantized output
- `nvidia/Metric-Video-Depth-Anything-Base/fp8`: quality gate rejected the quantized output
- `nvidia/Metric-Video-Depth-Anything-Base/nvfp4`: quality gate rejected the quantized output
- `nvidia/Metric-Video-Depth-Anything-Base/int4`: quality gate rejected the quantized output
- `nvidia/Metric-Video-Depth-Anything-Large/int4`: quality gate rejected the quantized output
- `amd/depth-anything-base/fp8`: quality gate rejected the quantized output
- `amd/depth-anything-indoor-large/fp8`: quality gate rejected the quantized output
- `amd/depth-anything-large/fp8`: quality gate rejected the quantized output
- `amd/depth-anything-outdoor-large/fp8`: quality gate rejected the quantized output
- `amd/DepthPro2-B/int8`: quality gate rejected the quantized output
- `amd/DepthPro2-B/fp8`: quality gate rejected the quantized output
- `amd/DepthPro2-B/int4`: quality gate rejected the quantized output
- `amd/DepthPro2-L/int8`: quality gate rejected the quantized output
- `amd/DepthPro2-L/fp8`: quality gate rejected the quantized output
- `amd/FlashDepth-L/fp8`: quality gate rejected the quantized output
- `amd/FlashDepth-Full/fp8`: quality gate rejected the quantized output
- `amd/Depth-Anything-V2-Metric-Indoor-Base/fp8`: quality gate rejected the quantized output
- `amd/Depth-Anything-V2-Metric-Indoor-Large/fp8`: quality gate rejected the quantized output
- `amd/Depth-Anything-V2-Metric-Outdoor-Large/fp8`: quality gate rejected the quantized output

## Depth map evidence

![FP16 versus quantized depth maps](depth_precision_contact_sheet.jpg)

## Evidence

- Per-model depth and diff maps: `visuals/<platform>/<model>/<long_edge>/`.
- Raw resumable state: `state-<platform>.json`.
- Machine-readable results: `results.json` and `results.csv`.
- NVIDIA INT8 uses symmetric Conv-only Q/DQ quantization; attention and normalization remain floating point.
- Deployment inference is GPU-only; CPU provider/output paths are rejected and are not benchmark passes.
- AMD INT4 is a weight-only MIGraphX storage format. Activations and attention remain floating point; it is not reported as native INT4 tensor-core compute.
- MXFP4 experiments are intentionally skipped on NVIDIA and AMD because there is no validated execution path.
- Unsupported or unavailable models are represented explicitly and are not reported as passing.
