# Base/Large GPU Precision Validation

Comparison covers FP32 and FP16 baselines plus every hardware-supported quantized mode.
All timing runs were serialized. GPU-only execution, finite depth, zero-free depth, label precision,
Spearman, normalized MAE, boundary F1, FPS gain, and P95 latency are enforced by the benchmark gate.


## Deferred Large Models

`MoGe3-L` and `DepthPro-Large` were intentionally not re-run after the TensorRT MoGe FP32/TF32 fallback triggered a driver reset. Their records are excluded from production validation until a separate safe validation pass is performed.

## Summary

| Platform | Model | Resolution | FP16 FPS | FP16 P95 ms | Best accepted mode | Decision |
|---|---|---:|---:|---:|---|---|
| amd | Depth-Anything-V2-Metric-Indoor-Base | 518 | 69.52 | 15.34 | FP16 | Experimental/Failed |
| amd | Depth-Anything-V2-Metric-Indoor-Large | 518 | 30.01 | 34.07 | FP16 | Experimental/Failed |
| amd | Depth-Anything-V2-Metric-Outdoor-Large | 518 | 28.96 | 35.05 | FP16 | Experimental/Failed |
| amd | DepthPro2-B | 512 | n/a | n/a | FP16 | Experimental/Failed |
| amd | DepthPro2-H | 512 | n/a | n/a | FP16 | Experimental/Failed |
| amd | DepthPro2-L | 512 | 36.57 | 28.09 | FP16 | Experimental/Failed |
| amd | FlashDepth-Full | 518 | 222.11 | 4.88 | FP16 | Experimental/Failed |
| amd | FlashDepth-L | 518 | 210.62 | 5.20 | FP16 | Experimental/Failed |
| amd | Metric-Video-Depth-Anything-Base | 518 | 525.18 | 2.39 | FP16 | Experimental/Failed |
| amd | Metric-Video-Depth-Anything-Large | 518 | 185.13 | 5.77 | FP16 | Experimental/Failed |
| amd | depth-anything-base | 518 | 69.15 | 15.13 | FP16 | Experimental/Failed |
| amd | depth-anything-indoor-large | 518 | 29.68 | 34.20 | FP16 | Experimental/Failed |
| amd | depth-anything-large | 518 | 29.62 | 34.66 | FP16 | Experimental/Failed |
| amd | depth-anything-outdoor-large | 518 | 29.18 | 34.65 | FP16 | Experimental/Failed |
| nvidia | Depth-Anything-V2-Metric-Indoor-Base | 518 | 101.87 | 14.40 | FP16 | Experimental/Failed |
| nvidia | Depth-Anything-V2-Metric-Indoor-Large | 518 | 103.77 | 10.96 | FP16 | Experimental/Failed |
| nvidia | Depth-Anything-V2-Metric-Outdoor-Large | 518 | 106.24 | 10.29 | FP16 | Experimental/Failed |
| nvidia | DepthPro2-B | 512 | 79.21 | 23.94 | FP16 | Experimental/Failed |
| nvidia | DepthPro2-H | 512 | 49.20 | 21.60 | FP16 | Experimental/Failed |
| nvidia | DepthPro2-L | 512 | n/a | n/a | FP16 | Experimental/Failed |
| nvidia | FlashDepth-Full | 518 | 829.19 | 1.34 | FP16 | Experimental/Failed |
| nvidia | FlashDepth-L | 518 | 871.27 | 1.27 | FP16 | Experimental/Failed |
| nvidia | Metric-Video-Depth-Anything-Base | 518 | 1237.23 | 1.79 | FP16 | Experimental/Failed |
| nvidia | Metric-Video-Depth-Anything-Large | 518 | 775.50 | 1.40 | FP8 | Recommended |
| nvidia | depth-anything-base | 518 | 107.56 | 15.54 | FP16 | Experimental/Failed |
| nvidia | depth-anything-indoor-large | 518 | 110.30 | 10.00 | FP16 | Experimental/Failed |
| nvidia | depth-anything-large | 518 | 106.22 | 10.20 | FP8 | Recommended |
| nvidia | depth-anything-outdoor-large | 518 | 104.09 | 11.21 | FP16 | Experimental/Failed |

## AMD · Depth-Anything-V2-Metric-Indoor-Base

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 20.05 | 49.88 | 50.49 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 69.52 | 14.38 | 15.34 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | ok | Experimental | 53.28 | 18.77 | 19.67 | 99.27 | FP32 | 0.99846 | 0.00734 | 0.97536 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 53.24 | 18.78 | 20.21 | 92.85 | FP32 | 0.96772 | 0.07151 | 0.71019 | 0 | 0 | yes |
| INT4 | ok | Experimental | 21.17 | 47.24 | 47.79 | 98.53 | FP32 | 0.98949 | 0.01468 | 0.94597 | 0 | 0 | yes |

![Depth-Anything-V2-Metric-Indoor-Base depth comparison](visuals/amd/Depth-Anything-V2-Metric-Indoor-Base/518/contact.jpg)

## AMD · Depth-Anything-V2-Metric-Indoor-Large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 8.96 | 111.58 | 139.16 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 30.01 | 33.33 | 34.07 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | ok | Experimental | 18.67 | 53.56 | 54.02 | 97.49 | FP32 | 0.99415 | 0.02507 | 0.86656 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 23.63 | 42.31 | 43.88 | 92.21 | FP32 | 0.93540 | 0.07791 | 0.52885 | 0 | 0 | yes |
| INT4 | ok | Experimental | 9.33 | 107.21 | 137.70 | 98.79 | FP32 | 0.99427 | 0.01206 | 0.96817 | 0 | 0 | yes |

![Depth-Anything-V2-Metric-Indoor-Large depth comparison](visuals/amd/Depth-Anything-V2-Metric-Indoor-Large/518/contact.jpg)

## AMD · Depth-Anything-V2-Metric-Outdoor-Large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 9.60 | 104.12 | 124.23 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 28.96 | 34.53 | 35.05 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | ok | Experimental | 19.68 | 50.82 | 51.60 | 99.48 | FP32 | 0.99933 | 0.00521 | 0.97509 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 23.89 | 41.86 | 42.29 | 95.74 | FP32 | 0.98041 | 0.04255 | 0.83836 | 0 | 0 | yes |
| INT4 | ok | Experimental | 9.67 | 103.46 | 115.36 | 98.59 | FP32 | 0.99516 | 0.01411 | 0.96966 | 0 | 0 | yes |

![Depth-Anything-V2-Metric-Outdoor-Large depth comparison](visuals/amd/Depth-Anything-V2-Metric-Outdoor-Large/518/contact.jpg)

## AMD · DepthPro2-B

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 27.98 | 35.74 | 36.81 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | failed | Failed | n/a | n/a | n/a | n/a | N/A | n/a | n/a | n/a | 0 | 0 | no |
| INT8 | quality_failed | Failed | 64.32 | 15.55 | 18.40 | 52.73 | FP32 | -0.39583 | 0.47269 | 0.13516 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 61.25 | 16.33 | 16.93 | 91.89 | FP32 | 0.98572 | 0.08109 | 0.90458 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 27.05 | 36.97 | 37.93 | 97.41 | FP32 | 0.97490 | 0.02587 | 0.95790 | 0 | 0 | yes |

![DepthPro2-B depth comparison](visuals/amd/DepthPro2-B/512/contact.jpg)

## AMD · DepthPro2-H

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | failed | Failed | n/a | n/a | n/a | n/a | N/A | n/a | n/a | n/a | 0 | 0 | no |
| FP16 | failed | Failed | n/a | n/a | n/a | n/a | N/A | n/a | n/a | n/a | 0 | 0 | no |
| INT8 | failed | Failed | n/a | n/a | n/a | n/a | N/A | n/a | n/a | n/a | 0 | 0 | no |
| FP8 | failed | Failed | n/a | n/a | n/a | n/a | N/A | n/a | n/a | n/a | 0 | 0 | no |
| INT4 | failed | Failed | n/a | n/a | n/a | n/a | N/A | n/a | n/a | n/a | 0 | 0 | no |

## AMD · DepthPro2-L

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 10.46 | 95.65 | 96.61 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 36.57 | 27.34 | 28.09 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 25.32 | 39.50 | 40.24 | 99.36 | FP32 | 0.74740 | 0.00637 | 0.94881 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 30.11 | 33.21 | 33.90 | 98.39 | FP32 | 0.94746 | 0.01608 | 0.89501 | 0 | 0 | yes |
| INT4 | ok | Experimental | 10.31 | 96.97 | 101.63 | 99.27 | FP32 | 0.98830 | 0.00735 | 0.94750 | 0 | 0 | yes |

![DepthPro2-L depth comparison](visuals/amd/DepthPro2-L/512/contact.jpg)

## AMD · FlashDepth-Full

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 83.22 | 12.02 | 15.65 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 222.11 | 4.50 | 4.88 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | ok | Experimental | 239.21 | 4.18 | 4.63 | 97.08 | FP32 | 0.98916 | 0.02919 | 0.90114 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 193.55 | 5.17 | 5.63 | 93.46 | FP32 | 0.93399 | 0.06543 | 0.73258 | 0 | 0 | yes |
| INT4 | ok | Experimental | 80.18 | 12.47 | 17.23 | 97.42 | FP32 | 0.98265 | 0.02581 | 0.88154 | 0 | 0 | yes |

![FlashDepth-Full depth comparison](visuals/amd/FlashDepth-Full/518/contact.jpg)

## AMD · FlashDepth-L

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 78.35 | 12.76 | 16.22 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 210.62 | 4.75 | 5.20 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | ok | Experimental | 154.42 | 6.48 | 6.88 | 99.34 | FP32 | 0.99381 | 0.00657 | 0.97336 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 185.83 | 5.38 | 5.85 | 93.69 | FP32 | 0.98288 | 0.06313 | 0.78285 | 0 | 0 | yes |
| INT4 | ok | Experimental | 72.20 | 13.85 | 19.30 | 99.34 | FP32 | 0.99664 | 0.00661 | 0.97250 | 0 | 0 | yes |

![FlashDepth-L depth comparison](visuals/amd/FlashDepth-L/518/contact.jpg)

## AMD · Metric-Video-Depth-Anything-Base

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 164.20 | 6.09 | 6.44 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 525.18 | 1.90 | 2.39 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| FP8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| INT4 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |

![Metric-Video-Depth-Anything-Base depth comparison](visuals/amd/Metric-Video-Depth-Anything-Base/518/contact.jpg)

## AMD · Metric-Video-Depth-Anything-Large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 77.90 | 12.84 | 16.00 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 185.13 | 5.40 | 5.77 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| FP8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| INT4 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |

![Metric-Video-Depth-Anything-Large depth comparison](visuals/amd/Metric-Video-Depth-Anything-Large/518/contact.jpg)

## AMD · depth-anything-base

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 22.79 | 43.87 | 44.41 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 69.15 | 14.46 | 15.13 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | ok | Experimental | 60.16 | 16.62 | 18.13 | 99.67 | FP32 | 0.99719 | 0.00332 | 0.98670 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 52.45 | 19.07 | 20.01 | 86.90 | FP32 | 0.99024 | 0.13102 | 0.69226 | 0 | 0 | yes |
| INT4 | ok | Experimental | 20.90 | 47.84 | 48.99 | 99.11 | FP32 | 0.99732 | 0.00892 | 0.96434 | 0 | 0 | yes |

![depth-anything-base depth comparison](visuals/amd/depth-anything-base/518/contact.jpg)

## AMD · depth-anything-indoor-large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 8.60 | 116.30 | 127.58 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 29.68 | 33.70 | 34.20 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | ok | Experimental | 19.62 | 50.98 | 51.75 | 99.75 | FP32 | 0.99716 | 0.00250 | 0.98792 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 23.99 | 41.69 | 42.87 | 90.01 | FP32 | 0.98240 | 0.09990 | 0.83499 | 0 | 0 | yes |
| INT4 | ok | Experimental | 9.69 | 103.19 | 104.12 | 99.27 | FP32 | 0.99621 | 0.00732 | 0.97002 | 0 | 0 | yes |

![depth-anything-indoor-large depth comparison](visuals/amd/depth-anything-indoor-large/518/contact.jpg)

## AMD · depth-anything-large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 9.53 | 104.95 | 127.42 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 29.62 | 33.76 | 34.66 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | ok | Experimental | 18.97 | 52.71 | 53.64 | 99.68 | FP32 | 0.99320 | 0.00315 | 0.99004 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 23.09 | 43.30 | 44.12 | 87.30 | FP32 | 0.97996 | 0.12701 | 0.66717 | 0 | 0 | yes |
| INT4 | ok | Experimental | 9.84 | 101.63 | 109.12 | 99.47 | FP32 | 0.99774 | 0.00527 | 0.97697 | 0 | 0 | yes |

![depth-anything-large depth comparison](visuals/amd/depth-anything-large/518/contact.jpg)

## AMD · depth-anything-outdoor-large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 10.72 | 93.28 | 94.45 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 29.18 | 34.27 | 34.65 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | ok | Experimental | 19.19 | 52.10 | 53.51 | 99.69 | FP32 | 0.99923 | 0.00314 | 0.97915 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 23.57 | 42.42 | 43.21 | 83.33 | FP32 | 0.94590 | 0.16666 | 0.75613 | 0 | 0 | yes |
| INT4 | ok | Experimental | 6.80 | 146.99 | 149.25 | 98.85 | FP32 | 0.99902 | 0.01145 | 0.96984 | 0 | 0 | yes |

![depth-anything-outdoor-large depth comparison](visuals/amd/depth-anything-outdoor-large/518/contact.jpg)

## NVIDIA · Depth-Anything-V2-Metric-Indoor-Base

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 91.98 | 10.87 | 11.64 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 101.87 | 9.82 | 14.40 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 50.44 | 19.83 | 25.44 | 17.38 | FP32 | 0.04385 | 0.82619 | 0.16775 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 58.86 | 16.99 | 40.07 | 94.36 | FP32 | 0.97708 | 0.05643 | 0.85023 | 0 | 0 | yes |
| NVFP4 | ok | Experimental | 71.55 | 13.98 | 24.67 | 97.77 | FP32 | 0.98375 | 0.02230 | 0.95402 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 74.33 | 13.45 | 22.07 | 66.40 | FP32 | 0.88479 | 0.33599 | 0.75270 | 0 | 0 | yes |

![Depth-Anything-V2-Metric-Indoor-Base depth comparison](visuals/nvidia/Depth-Anything-V2-Metric-Indoor-Base/518/contact.jpg)

## NVIDIA · Depth-Anything-V2-Metric-Indoor-Large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 34.70 | 28.82 | 29.88 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 103.77 | 9.64 | 10.96 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 122.05 | 8.19 | 9.21 | 71.61 | FP32 | 0.25129 | 0.28390 | 0.19086 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 97.98 | 10.21 | 22.36 | 97.85 | FP32 | 0.97994 | 0.02147 | 0.78352 | 0 | 0 | yes |
| NVFP4 | quality_failed | Failed | 96.53 | 10.36 | 11.17 | 96.69 | FP32 | 0.93487 | 0.03305 | 0.95809 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 74.96 | 13.34 | 24.89 | 93.79 | FP32 | 0.68758 | 0.06208 | 0.87388 | 0 | 0 | yes |

![Depth-Anything-V2-Metric-Indoor-Large depth comparison](visuals/nvidia/Depth-Anything-V2-Metric-Indoor-Large/518/contact.jpg)

## NVIDIA · Depth-Anything-V2-Metric-Outdoor-Large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 34.65 | 28.86 | 29.77 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 106.24 | 9.41 | 10.29 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 124.11 | 8.06 | 8.84 | 82.29 | FP32 | 0.77541 | 0.17708 | 0.58260 | 0 | 0 | yes |
| FP8 | ok | Experimental | 44.03 | 22.71 | 29.42 | 98.41 | FP32 | 0.98913 | 0.01589 | 0.90701 | 0 | 0 | yes |
| NVFP4 | ok | Experimental | 93.50 | 10.69 | 11.46 | 98.55 | FP32 | 0.99292 | 0.01452 | 0.95294 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 62.84 | 15.91 | 27.99 | 91.84 | FP32 | 0.91556 | 0.08160 | 0.86982 | 0 | 0 | yes |

![Depth-Anything-V2-Metric-Outdoor-Large depth comparison](visuals/nvidia/Depth-Anything-V2-Metric-Outdoor-Large/518/contact.jpg)

## NVIDIA · DepthPro2-B

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 109.62 | 9.12 | 9.75 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 79.21 | 12.63 | 23.94 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| FP8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| NVFP4 | quality_failed | Failed | 60.98 | 16.40 | 24.70 | 90.80 | FP32 | 0.91233 | 0.09204 | 0.79848 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 66.18 | 15.11 | 20.23 | 90.69 | FP32 | 0.76113 | 0.09313 | 0.72055 | 0 | 0 | yes |

![DepthPro2-B depth comparison](visuals/nvidia/DepthPro2-B/512/contact.jpg)

## NVIDIA · DepthPro2-H

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 25.89 | 38.62 | 39.33 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 49.20 | 20.33 | 21.60 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| FP8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| NVFP4 | ok | Experimental | 44.19 | 22.63 | 23.40 | 99.21 | FP32 | 0.99823 | 0.00786 | 0.96389 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 46.32 | 21.59 | 22.40 | 92.71 | FP32 | 0.97162 | 0.07294 | 0.86251 | 0 | 0 | yes |

![DepthPro2-H depth comparison](visuals/nvidia/DepthPro2-H/512/contact.jpg)

## NVIDIA · DepthPro2-L

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 43.35 | 23.07 | 24.14 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | failed | Failed | n/a | n/a | n/a | n/a | N/A | n/a | n/a | n/a | 0 | 0 | no |
| INT8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| FP8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| NVFP4 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| INT4 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |

![DepthPro2-L depth comparison](visuals/nvidia/DepthPro2-L/512/contact.jpg)

## NVIDIA · FlashDepth-Full

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 342.40 | 2.92 | 3.03 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 829.19 | 1.21 | 1.34 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 829.50 | 1.21 | 2.46 | 94.32 | FP32 | 0.88596 | 0.05682 | 0.75851 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 904.57 | 1.11 | 2.18 | 97.55 | FP32 | 0.97416 | 0.02454 | 0.88930 | 0 | 0 | yes |
| NVFP4 | quality_failed | Failed | 728.17 | 1.37 | 1.52 | 94.08 | FP32 | 0.92848 | 0.05921 | 0.81666 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 738.40 | 1.35 | 1.50 | 88.74 | FP32 | 0.90231 | 0.11258 | 0.81661 | 0 | 0 | yes |

![FlashDepth-Full depth comparison](visuals/nvidia/FlashDepth-Full/518/contact.jpg)

## NVIDIA · FlashDepth-L

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 332.74 | 3.01 | 3.11 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 871.27 | 1.15 | 1.27 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 972.29 | 1.03 | 2.45 | 80.57 | FP32 | 0.75168 | 0.19432 | 0.61985 | 0 | 0 | yes |
| FP8 | ok | Experimental | 993.70 | 1.01 | 2.08 | 98.13 | FP32 | 0.99630 | 0.01867 | 0.85448 | 0 | 0 | yes |
| NVFP4 | ok | Experimental | 801.92 | 1.25 | 1.39 | 98.39 | FP32 | 0.99671 | 0.01612 | 0.95842 | 0 | 0 | yes |
| INT4 | ok | Experimental | 827.37 | 1.21 | 1.36 | 96.24 | FP32 | 0.99237 | 0.03756 | 0.90450 | 0 | 0 | yes |

![FlashDepth-L depth comparison](visuals/nvidia/FlashDepth-L/518/contact.jpg)

## NVIDIA · Metric-Video-Depth-Anything-Base

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 724.93 | 1.38 | 1.56 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 1237.23 | 0.81 | 1.79 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 1248.90 | 0.80 | 1.40 | 64.29 | FP32 | 0.22428 | 0.35712 | 0.20656 | 0 | 0 | yes |
| FP8 | quality_failed | Failed | 1222.11 | 0.82 | 1.54 | 94.64 | FP32 | 0.96190 | 0.05360 | 0.83296 | 0 | 0 | yes |
| NVFP4 | quality_failed | Failed | 1079.57 | 0.93 | 1.57 | 92.40 | FP32 | 0.94390 | 0.07605 | 0.87072 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 1107.15 | 0.90 | 1.55 | 80.63 | FP32 | 0.60051 | 0.19365 | 0.58463 | 0 | 0 | yes |

![Metric-Video-Depth-Anything-Base depth comparison](visuals/nvidia/Metric-Video-Depth-Anything-Base/518/contact.jpg)

## NVIDIA · Metric-Video-Depth-Anything-Large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 298.74 | 3.35 | 3.45 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 775.50 | 1.29 | 1.40 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | failed | Failed | n/a | n/a | n/a | n/a | FP32 | n/a | n/a | n/a | 0 | 0 | no |
| FP8 | ok | Recommended | 877.35 | 1.14 | 1.35 | 97.99 | FP32 | 0.99460 | 0.02008 | 0.87431 | 0 | 0 | yes |
| NVFP4 | ok | Experimental | 700.69 | 1.43 | 1.56 | 97.75 | FP32 | 0.99606 | 0.02249 | 0.94735 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 733.63 | 1.36 | 1.49 | 92.33 | FP32 | 0.95136 | 0.07673 | 0.88978 | 0 | 0 | yes |

![Metric-Video-Depth-Anything-Large depth comparison](visuals/nvidia/Metric-Video-Depth-Anything-Large/518/contact.jpg)

## NVIDIA · depth-anything-base

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 91.22 | 10.96 | 12.47 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 107.56 | 9.30 | 15.54 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 65.38 | 15.29 | 23.94 | 68.25 | FP32 | 0.68743 | 0.31748 | 0.17079 | 0 | 0 | yes |
| FP8 | ok | Experimental | 64.90 | 15.41 | 20.35 | 98.21 | FP32 | 0.99677 | 0.01792 | 0.96134 | 0 | 0 | yes |
| NVFP4 | ok | Experimental | 58.16 | 17.19 | 23.80 | 98.78 | FP32 | 0.99605 | 0.01216 | 0.96011 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 65.48 | 15.27 | 22.29 | 90.22 | FP32 | 0.89170 | 0.09784 | 0.81494 | 0 | 0 | yes |

![depth-anything-base depth comparison](visuals/nvidia/depth-anything-base/518/contact.jpg)

## NVIDIA · depth-anything-indoor-large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 34.11 | 29.31 | 30.33 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 110.30 | 9.07 | 10.00 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 124.09 | 8.06 | 8.79 | 78.50 | FP32 | 0.84192 | 0.21498 | 0.46641 | 0 | 0 | yes |
| FP8 | ok | Experimental | 75.06 | 13.32 | 22.06 | 97.08 | FP32 | 0.98998 | 0.02916 | 0.95207 | 0 | 0 | yes |
| NVFP4 | ok | Experimental | 80.64 | 12.40 | 25.41 | 98.96 | FP32 | 0.99682 | 0.01035 | 0.94969 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 41.79 | 23.93 | 33.01 | 91.33 | FP32 | 0.96635 | 0.08669 | 0.85982 | 0 | 0 | yes |

![depth-anything-indoor-large depth comparison](visuals/nvidia/depth-anything-indoor-large/518/contact.jpg)

## NVIDIA · depth-anything-large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 34.58 | 28.92 | 29.78 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 106.22 | 9.41 | 10.20 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 124.75 | 8.02 | 8.74 | 77.10 | FP32 | 0.85380 | 0.22904 | 0.43351 | 0 | 0 | yes |
| FP8 | ok | Recommended | 128.67 | 7.77 | 8.53 | 97.92 | FP32 | 0.98896 | 0.02076 | 0.96189 | 0 | 0 | yes |
| NVFP4 | ok | Experimental | 98.11 | 10.19 | 11.22 | 99.17 | FP32 | 0.99275 | 0.00833 | 0.97461 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 56.37 | 17.74 | 27.24 | 93.00 | FP32 | 0.93246 | 0.07002 | 0.89007 | 0 | 0 | yes |

![depth-anything-large depth comparison](visuals/nvidia/depth-anything-large/518/contact.jpg)

## NVIDIA · depth-anything-outdoor-large

| Precision | Status | Decision | FPS | Mean ms | P95 ms | Accuracy % | Ref | Spearman | NMAE | Boundary F1 | NaN/Inf | Zeros | GPU only |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| FP32 | ok | Baseline | 34.47 | 29.01 | 30.07 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | ok | Baseline | 104.09 | 9.61 | 11.21 | n/a | N/A | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 | quality_failed | Failed | 124.88 | 8.01 | 8.77 | 80.52 | FP32 | 0.84536 | 0.19484 | 0.45462 | 0 | 0 | yes |
| FP8 | ok | Experimental | 101.02 | 9.90 | 20.08 | 98.58 | FP32 | 0.99530 | 0.01422 | 0.94212 | 0 | 0 | yes |
| NVFP4 | ok | Experimental | 97.67 | 10.24 | 11.11 | 98.94 | FP32 | 0.99213 | 0.01062 | 0.95325 | 0 | 0 | yes |
| INT4 | quality_failed | Failed | 59.19 | 16.89 | 27.92 | 94.26 | FP32 | 0.82998 | 0.05742 | 0.80676 | 0 | 0 | yes |

![depth-anything-outdoor-large depth comparison](visuals/nvidia/depth-anything-outdoor-large/518/contact.jpg)
