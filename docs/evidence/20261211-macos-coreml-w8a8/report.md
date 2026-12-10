# macOS Core ML Quantization

Inputs use 288×512 for DepthPro2 and 294×518 for the 14-pixel aligned families.

| Model | Status | Profile | FP32 ms/FPS | Quantized ms/FPS | Speedup | Norm. RMSE | Norm. P95 | Correlation | A8 q/dq | W8 dequant | Finite | Nonzero | W8A8 trial | Selection gate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| DepthPro2-S | ok | int8-linear-per-channel | 39.7/25.2 | 40.0/25.0 | 0.995x | 0.0014 | 0.0034 | 0.99998 | 0/0 | 0 | True | 0.5815 | rejected: ValueError: In op, of type add, named input_237, the named input `y` must have the same... | pass |
| DepthPro2-B | ok | int8-linear-per-channel | 121.9/8.2 | 120.0/8.3 | 1.016x | 0.0018 | 0.0033 | 0.99996 | 0/0 | 0 | True | 0.5761 | rejected: ValueError: In op, of type add, named input_237, the named input `y` must have the same... | pass |
| DepthPro2-L | ok | int8-linear-per-channel | 407.7/2.5 | 410.1/2.4 | 0.994x | 0.0011 | 0.0026 | 0.99999 | 0/0 | 0 | True | 0.5688 | rejected: RuntimeError: W8A8 calibration skipped for model package 1.24 GiB > 1.00 GiB safety limit | pass |
| DepthPro2-H | ok | int8-linear-per-channel | 922.9/1.1 | 908.5/1.1 | 1.016x | 0.0009 | 0.0017 | 0.99999 | 0/0 | 0 | True | 0.5708 | rejected: W8A8 calibration exceeded the bounded model-size safety limit | pass |
| MoGe3-L | ok | int8-linear-per-channel | 3872.8/0.3 | 3846.4/0.3 | 1.007x | 0.0031 | 0.0049 | 0.99986 | 0/0 | 0 | True | 1.0000 | rejected: W8A8 calibration exceeded the bounded model-size safety limit | pass |
| MoGe3-G | ok | int8-linear-per-channel | 12583.5/0.1 | 12147.1/0.1 | 1.036x | 0.0012 | 0.0017 | 0.99998 | 0/0 | 0 | True | 1.0000 | rejected: W8A8 calibration exceeded the bounded model-size safety limit | pass |
| FlashDepth-S | ok | int8-linear-per-channel | 44.4/22.5 | 44.5/22.5 | 0.997x | 0.0015 | 0.0031 | 0.99994 | 0/0 | 0 | True | 0.5027 | rejected: quality/performance gate | pass |
| FlashDepth-L | ok | int8-linear-per-channel | 392.0/2.6 | 391.6/2.6 | 1.001x | 0.0010 | 0.0022 | 0.99999 | 0/0 | 0 | True | 0.5717 | rejected: quality/performance gate | pass |
| FlashDepth-Full | ok | int8-linear-per-channel | 364.5/2.7 | 365.9/2.7 | 0.996x | 0.0051 | 0.0089 | 0.99989 | 0/0 | 0 | True | 0.5655 | rejected: quality/performance gate | pass |

A non-finite, all-zero, constant, or quality-gated candidate is rejected. A rejected row keeps the full-precision model active. The gate uses deterministic calibration samples; the numeric quality columns and depth maps use the media frame.
W8A8 is attempted first. If Core ML cannot build a mixed-precision-safe activation graph, fails the depth/temporal/performance gates, or exceeds the bounded calibration budget, the selector uses verified INT8 weight-only compression instead.

## Depth Maps

- [DepthPro2-S](DepthPro2-S/depth_comparison.png)
- [DepthPro2-B](DepthPro2-B/depth_comparison.png)
- [DepthPro2-L](DepthPro2-L/depth_comparison.png)
- [DepthPro2-H](DepthPro2-H/depth_comparison.png)
- [MoGe3-L](MoGe3-L/depth_comparison.png)
- [MoGe3-G](MoGe3-G/depth_comparison.png)
- [FlashDepth-S](FlashDepth-S/depth_comparison.png)
- [FlashDepth-L](FlashDepth-L/depth_comparison.png)
- [FlashDepth-Full](FlashDepth-Full/depth_comparison.png)
