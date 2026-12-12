# GPU Precision Matrix Report

This report covers the registered Desktop2Stereo depth model matrix. The FP16 run is the reference baseline; accelerated modes are accepted only when their inference remains on the GPU, label the requested precision, and pass finite/zero/quality gates.

- Planned models per platform: nvidia=63, amd=4
- Run status: partial
- Available/unavailable/failed model entries: nvidia=17/46/0; amd=4/0/0
- Evaluated rows: 101 (quantized rows: 34)
- Rows with NaN/Inf/zero failures: 0
- Rows with explicit fallback errors: 0
- Rows with quality-gate failures: 1
- Quality gate: Spearman >= 0.90 and normalized MAE <= 0.10 against FP16.
- Benchmark protocol: nvidia warmup=10, iterations=50, temporal_frames=8; amd warmup=10, iterations=50, temporal_frames=8.

## Coverage

| Platform | Planned models | Available | Unavailable | Passed models | Failed models | Mode rows |
|---|---:|---:|---:|---:|---:|---:|
| nvidia | 63 | 17 | 46 | 17 | 0 | 89 |
| amd | 4 | 4 | 0 | 4 | 0 | 12 |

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
| nvidia | Distill-Any-Depth-Large | FP16, INT8 |
| nvidia | Depth-Anything-V2-Small | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Depth-Anything-V2-Base | FP16, INT8, FP8, NVFP4, INT4 |
| nvidia | Depth-Anything-V2-Large | FP16, INT8 |
| nvidia | InfiniDepth-Small | FP16, INT8 |
| nvidia | InfiniDepth-SmallPlus | FP16, INT8 |
| nvidia | InfiniDepth-Base | FP16, INT8 |
| nvidia | InfiniDepth-Large | FP16, INT8 |
| nvidia | Video-Depth-Anything-Small | FP16 |
| nvidia | Video-Depth-Anything-Base | FP16 |
| nvidia | Video-Depth-Anything-Large | FP16 |
| nvidia | DA3-SMALL | FP16, INT8 |
| nvidia | DA3-BASE | FP16, INT8 |
| nvidia | DA3-LARGE | FP16, INT8 |
| nvidia | FlashDepth-S | FP16 |
| amd | Distill-Any-Depth-Small | FP16, INT8, FP8 |
| amd | Distill-Any-Depth-Base | FP16, INT8, FP8 |
| amd | Distill-Any-Depth-Large | FP16, INT8, FP8 |
| amd | FlashDepth-S | FP16, INT8, FP8 |

## Performance and validity

| Platform | Model | Precision | Status | FPS | FP16 FPS ratio | Mean ms | Median ms | P90 ms | P95 ms | P99 ms | Build/load ms | Peak VRAM MB | Spearman | NMAE | RMSE | Boundary F1 | NaN/Inf | Zeros |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nvidia | Distill-Any-Depth-Small | fp16 | ok | 262.56 | 1.00x | 3.81 | 2.94 | 5.55 | 9.42 | 10.90 | 15100.7 | 11.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Distill-Any-Depth-Small | int8 | ok | 262.17 | 1.00x | 3.81 | 3.20 | 5.58 | 6.24 | 6.85 | 1575.4 | 576.2 | 0.9852 | 0.0195 | 0.0266 | 0.4955 | 0 | 0 |
| nvidia | Distill-Any-Depth-Small | fp8 | ok | 233.17 | 0.89x | 4.29 | 3.06 | 8.68 | 10.89 | 12.40 | 542.2 | 13.5 | 0.9999 | 0.0005 | 0.0007 | 0.9971 | 0 | 0 |
| nvidia | Distill-Any-Depth-Small | nvfp4 | ok | 223.32 | 0.85x | 4.48 | 3.48 | 9.04 | 10.25 | 10.27 | 498.4 | 13.5 | 0.9876 | 0.0477 | 0.0594 | 0.8781 | 0 | 0 |
| nvidia | Distill-Any-Depth-Small | int4 | ok | 230.35 | 0.88x | 4.34 | 3.58 | 4.99 | 9.94 | 11.60 | 1362.6 | 576.2 | 0.9929 | 0.0348 | 0.0468 | 0.8832 | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | fp16 | ok | 208.88 | 1.00x | 4.79 | 3.86 | 5.65 | 6.38 | 17.92 | 501.7 | 11.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | int8 | ok | 114.91 | 0.55x | 8.70 | 10.44 | 14.19 | 14.55 | 16.33 | 1479.8 | 576.2 | 0.9716 | 0.0264 | 0.0352 | 0.2045 | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | fp8 | ok | 193.80 | 0.93x | 5.16 | 3.70 | 5.61 | 15.94 | 17.40 | 787.4 | 13.5 | 0.9999 | 0.0013 | 0.0020 | 0.9901 | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | nvfp4 | ok | 185.20 | 0.89x | 5.40 | 5.20 | 7.13 | 10.91 | 14.63 | 596.8 | 13.5 | 0.9695 | 0.0448 | 0.0563 | 0.9201 | 0 | 0 |
| nvidia | Distill-Any-Depth-Base | int4 | ok | 193.96 | 0.93x | 5.16 | 3.93 | 5.75 | 13.51 | 15.08 | 1430.4 | 576.2 | 0.9959 | 0.0346 | 0.0441 | 0.9218 | 0 | 0 |
| nvidia | Distill-Any-Depth-Large | fp16 | ok | 120.04 | 1.00x | 8.33 | 8.27 | 8.79 | 9.01 | 9.17 | 1094.4 | 11.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Distill-Any-Depth-Large | int8 | ok | 123.30 | 1.03x | 8.11 | 8.06 | 8.37 | 8.58 | 8.79 | 76572.1 | 576.2 | 0.9591 | 0.0375 | 0.0468 | 0.1607 | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | fp16 | ok | 250.13 | 1.00x | 4.00 | 2.83 | 9.95 | 11.13 | 11.80 | 399.7 | 11.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | int8 | ok | 247.21 | 0.99x | 4.05 | 3.10 | 5.05 | 11.21 | 14.36 | 1317.9 | 576.2 | 0.9777 | 0.0260 | 0.0325 | 0.4725 | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | fp8 | ok | 253.90 | 1.02x | 3.94 | 2.92 | 4.87 | 10.79 | 11.18 | 447.6 | 13.5 | 0.9995 | 0.0005 | 0.0008 | 0.9961 | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | nvfp4 | ok | 239.87 | 0.96x | 4.17 | 3.34 | 4.89 | 9.84 | 10.52 | 421.8 | 13.5 | 0.9621 | 0.0302 | 0.0371 | 0.8738 | 0 | 0 |
| nvidia | Depth-Anything-V2-Small | int4 | ok | 224.44 | 0.90x | 4.46 | 3.31 | 9.43 | 9.98 | 10.27 | 1278.3 | 576.2 | 0.9894 | 0.0424 | 0.0529 | 0.8614 | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | fp16 | ok | 215.30 | 1.00x | 4.64 | 3.64 | 5.32 | 5.52 | 16.81 | 449.4 | 11.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | int8 | ok | 169.48 | 0.79x | 5.90 | 3.92 | 10.94 | 12.02 | 12.65 | 1424.1 | 576.2 | 0.9099 | 0.0355 | 0.0461 | 0.1435 | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | fp8 | ok | 211.81 | 0.98x | 4.72 | 3.62 | 5.23 | 12.75 | 16.74 | 722.3 | 13.5 | 0.9995 | 0.0007 | 0.0015 | 0.9885 | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | nvfp4 | ok | 193.93 | 0.90x | 5.16 | 3.97 | 5.77 | 14.62 | 15.68 | 570.4 | 13.5 | 0.9686 | 0.0389 | 0.0508 | 0.9291 | 0 | 0 |
| nvidia | Depth-Anything-V2-Base | int4 | ok | 185.52 | 0.86x | 5.39 | 4.15 | 8.36 | 11.98 | 14.02 | 1427.8 | 576.2 | 0.9784 | 0.0456 | 0.0631 | 0.9104 | 0 | 0 |
| nvidia | Depth-Anything-V2-Large | fp16 | ok | 107.69 | 1.00x | 9.29 | 7.88 | 7.96 | 8.05 | 80.57 | 910.8 | 11.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Depth-Anything-V2-Large | int8 | ok | 122.08 | 1.13x | 8.19 | 7.99 | 8.78 | 9.09 | 9.55 | 62429.4 | 576.2 | 0.9332 | 0.0560 | 0.0705 | 0.1274 | 0 | 0 |
| nvidia | InfiniDepth-Small | fp16 | ok | 137.62 | 1.00x | 7.27 | 7.09 | 7.67 | 7.99 | 8.59 | 957.3 | 11.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-Small | int8 | ok | 142.35 | 1.03x | 7.03 | 6.88 | 7.54 | 7.84 | 8.03 | 42408.1 | 575.9 | 0.9345 | 0.0545 | 0.0988 | 0.5314 | 0 | 0 |
| nvidia | InfiniDepth-SmallPlus | fp16 | ok | 134.02 | 1.00x | 7.46 | 7.35 | 7.79 | 7.89 | 8.99 | 345.5 | 11.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-SmallPlus | int8 | ok | 140.36 | 1.05x | 7.12 | 7.04 | 7.47 | 7.53 | 8.13 | 35754.9 | 575.9 | 0.9828 | 0.0193 | 0.0351 | 0.8293 | 0 | 0 |
| nvidia | InfiniDepth-Base | fp16 | ok | 104.94 | 1.00x | 9.53 | 9.38 | 10.05 | 10.31 | 10.69 | 457.1 | 11.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-Base | int8 | ok | 102.18 | 0.97x | 9.79 | 9.84 | 10.23 | 10.49 | 10.65 | 50851.9 | 575.9 | 0.9603 | 0.0149 | 0.0328 | 0.8426 | 0 | 0 |
| nvidia | InfiniDepth-Large | fp16 | ok | 77.22 | 1.00x | 12.95 | 12.91 | 13.62 | 13.86 | 14.12 | 780.7 | 11.6 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | InfiniDepth-Large | int8 | ok | 77.83 | 1.01x | 12.85 | 12.82 | 13.24 | 13.52 | 13.94 | 73417.8 | 575.9 | 0.9738 | 0.0146 | 0.0250 | 0.8576 | 0 | 0 |
| nvidia | ZipDepth-Base | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | ZipDepth-Small | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | Video-Depth-Anything-Small | fp16 | ok | 2053.26 | 1.00x | 0.49 | 0.30 | 0.98 | 1.48 | 2.74 | 2011.3 | 51.2 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Base | fp16 | ok | 1827.44 | 1.00x | 0.55 | 0.41 | 1.09 | 1.55 | 2.02 | 1938.4 | 51.2 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | Video-Depth-Anything-Large | fp16 | ok | 976.54 | 1.00x | 1.02 | 1.03 | 1.09 | 1.12 | 1.17 | 2265.4 | 51.2 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-SMALL | fp16 | ok | 135.24 | 1.00x | 7.39 | 3.40 | 4.67 | 10.57 | 176.53 | 54502.6 | 11.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-SMALL | int8 | ok | 245.42 | 1.81x | 4.07 | 3.38 | 6.30 | 6.48 | 7.00 | 45136.7 | 576.2 | 0.9925 | 0.0360 | 0.0475 | 0.8928 | 0 | 0 |
| nvidia | DA3-BASE | fp16 | ok | 43.77 | 1.00x | 22.84 | 24.21 | 27.75 | 28.81 | 31.07 | 57417.1 | 11.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-BASE | int8 | ok | 42.93 | 0.98x | 23.30 | 23.84 | 26.98 | 27.67 | 28.68 | 48251.4 | 576.2 | 0.9403 | 0.0363 | 0.0437 | 0.8247 | 0 | 0 |
| nvidia | DA3-LARGE | fp16 | ok | 110.72 | 1.00x | 9.03 | 8.79 | 9.58 | 9.97 | 10.43 | 49502.3 | 11.8 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | DA3-LARGE | int8 | ok | 114.98 | 1.04x | 8.70 | 8.58 | 9.10 | 9.40 | 9.67 | 69169.9 | 576.2 | 0.9828 | 0.0503 | 0.0668 | 0.8163 | 0 | 0 |
| nvidia | DA3-GIANT | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | DA3METRIC-LARGE | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | DA3NESTED-GIANT-LARGE | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | DA3MONO-LARGE | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Small | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Base | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | Depth-Anything-V2-Metric-Indoor-Small | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | Metric-Video-Depth-Anything-Small | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | Metric-Video-Depth-Anything-Base | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | Metric-Video-Depth-Anything-Large | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | depth-anything-small | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | depth-anything-base | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | depth-anything-large | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | depth-anything-indoor-large | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | depth-anything-outdoor-large | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-dinov2-small-kitti | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-dinov2-base-kitti | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-dinov2-large-kitti | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-dinov2-giant-kitti | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-dinov2-small-nyu | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-dinov2-base-nyu | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-dinov2-large-nyu | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-dinov2-giant-nyu | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | depth-ai | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-hybrid-midas | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-beit-base-384 | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-beit-large-512 | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-large | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | dpt-large-redesign | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | zoedepth-nyu-kitti | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | zoedepth-nyu | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | zoedepth-kitti | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | DepthPro-Large | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | DepthPro2-S | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | DepthPro2-B | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | DepthPro2-L | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | DepthPro2-H | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | MoGe3-L | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | MoGe3-G | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | FlashDepth-S | fp16 | ok | 1726.68 | 1.00x | 0.58 | 0.38 | 1.09 | 1.56 | 1.76 | 48108.4 | 49.4 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | FlashDepth-S | int8 | quality_failed | 1398.88 | 0.81x | 0.71 | 0.46 | 1.58 | 1.83 | 2.05 | 83960.6 | 386.5 | 0.8973 | 0.1933 | 0.3123 | 0.3644 | 0 | 0 |
| nvidia | FlashDepth-L | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| nvidia | FlashDepth-Full | n/a | unavailable | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | None | None |
| amd | Distill-Any-Depth-Small | fp16 | ok | 62.48 | 1.00x | 16.01 | 16.01 | 16.14 | 16.20 | 16.44 | 2610.8 | 11.1 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Small | int8 | ok | 77.28 | 1.24x | 12.94 | 12.90 | 13.14 | 13.27 | 14.71 | 3422.6 | 576.2 | 0.9963 | 0.0064 | 0.0097 | 0.9204 | 0 | 0 |
| amd | Distill-Any-Depth-Small | fp8 | ok | 107.03 | 1.71x | 9.34 | 8.81 | 12.07 | 12.22 | 12.55 | 3653.1 | 576.2 | 0.9640 | 0.0660 | 0.0956 | 0.3959 | 0 | 0 |
| amd | Distill-Any-Depth-Base | fp16 | ok | 24.34 | 1.00x | 41.09 | 41.09 | 41.24 | 41.33 | 42.88 | 3217.0 | 11.1 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Base | int8 | ok | 27.07 | 1.11x | 36.94 | 36.95 | 37.12 | 37.17 | 37.21 | 4759.5 | 576.2 | 0.9921 | 0.0079 | 0.0112 | 0.8467 | 0 | 0 |
| amd | Distill-Any-Depth-Base | fp8 | ok | 64.80 | 2.66x | 15.43 | 15.35 | 15.55 | 15.62 | 18.76 | 4058.9 | 576.2 | 0.9800 | 0.0736 | 0.1038 | 0.3099 | 0 | 0 |
| amd | Distill-Any-Depth-Large | fp16 | ok | 33.20 | 1.00x | 30.12 | 30.10 | 30.27 | 30.33 | 30.63 | 4350.5 | 11.1 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Large | int8 | ok | 9.66 | 0.29x | 103.47 | 105.57 | 112.54 | 112.63 | 112.72 | 10686.4 | 576.2 | 0.9920 | 0.0123 | 0.0158 | 0.5281 | 0 | 0 |
| amd | Distill-Any-Depth-Large | fp8 | ok | 26.28 | 0.79x | 38.06 | 38.03 | 38.13 | 38.18 | 40.35 | 8167.2 | 576.2 | 0.9705 | 0.0727 | 0.1099 | 0.3196 | 0 | 0 |
| amd | FlashDepth-S | fp16 | ok | 528.89 | 1.00x | 1.89 | 1.84 | 2.26 | 2.34 | 2.40 | 3526.4 | 49.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | FlashDepth-S | int8 | ok | 639.75 | 1.21x | 1.56 | 1.51 | 1.91 | 1.99 | 2.12 | 4574.7 | 386.5 | 0.9862 | 0.0240 | 0.0426 | 0.4888 | 0 | 0 |
| amd | FlashDepth-S | fp8 | ok | 987.75 | 1.87x | 1.01 | 0.95 | 1.40 | 1.47 | 1.59 | 5036.0 | 386.5 | 0.9577 | 0.0524 | 0.0883 | 0.4650 | 0 | 0 |

## Fail-closed findings

- `nvidia/FlashDepth-S/int8`: quality gate rejected the quantized output

## Depth map evidence

![FP16 versus quantized depth maps](depth_precision_contact_sheet.jpg)

## Evidence

- Per-model depth and diff maps: `visuals/<platform>/<model>/<long_edge>/`.
- Raw resumable state: `state-<platform>.json`.
- Machine-readable results: `results.json` and `results.csv`.
- NVIDIA INT8 uses symmetric Conv-only Q/DQ quantization; attention and normalization remain floating point.
- Unsupported or unavailable models are represented explicitly and are not reported as passing.
- GUI precision layout: `gui_precision_aligned_layout.png`.
- OpenXR integration validation: `openxr_validation_summary.json`.
