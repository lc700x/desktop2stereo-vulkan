# INT8 Depth Quantization Report

FP32, FP16, and INT8 depth inference were compared at requested 16:9 long edges 512 and 508.
Actual patch-aligned input sizes may differ and are recorded per row.

- Evaluated pairs: 12
- Planned pairs: 252
- Pending/unreported pairs: 240
- Run status: partial
- Accepted INT8 results: 6
- Structural validity: 12/12 evaluated INT8 maps finite with no zero values.
- FP16 validity: 12/12 evaluated FP16 maps finite with no zero values.
- Maximum observed INT8 nonfinite samples: 0; maximum zero samples: 0.
- Maximum observed FP16 nonfinite samples: 0; maximum zero samples: 0.
- Acceptance gate: any FPS improvement, Spearman >= 0.90, normalized MAE <= 0.10, no NaN/Inf/zero depth.
- TensorRT FP16 builds allow TF32 for layers that cannot remain safely in FP16; the previously all-NaN Distill-Any-Depth-Base 512 run now passes.
- Final normalized depth is finite and clamped to a strictly positive minimum, eliminating zero-valued far-plane samples.
- Per-pair evidence: `visuals/<platform>/<model>/<long_edge>/fp32_depth.png`, `fp16_depth.png`, `int8_depth.png`, and `int8_diff.png`.
- Interruption: Stopped after representative accelerated-model runs; remaining model builds exceeded the local validation window.

## Environments

| Platform | GPU | Torch | Accelerator runtime |
|---|---|---|---|
| nvidia | NVIDIA GeForce RTX 2070 | 2.11.0+cu128 | 10.14.1.48.post1 |
| amd | AMD Radeon RX 9060 XT | 2.11.0+rocm10.1.0a20260822 | 0.1.2 |

## FP32 vs FP16 vs INT8

| Platform | Model | Long edge | Actual input | FP32 FPS | FP16 FPS | INT8 FPS | INT8/FP32 | INT8/FP16 | FP16 NaN/Inf | FP16 Zeros | INT8 Spearman | INT8 NMAE | INT8 NaN/Inf | INT8 Zeros | INT8 Valid | INT8 Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| nvidia | FlashDepth-S | 512 | [294, 518] | 50.59 | 63.17 | 64.32 | 1.27x | 1.02x | 0 | 0 | 0.9833 | 0.0101 | 0 | 0 | True | True |
| nvidia | Distill-Any-Depth-Small | 512 | [294, 518] | 62.56 | 217.09 | 69.72 | 1.11x | 0.32x | 0 | 0 | 0.9975 | 0.0050 | 0 | 0 | True | True |
| nvidia | Distill-Any-Depth-Small | 508 | [294, 504] | 70.56 | 85.88 | 73.25 | 1.04x | 0.85x | 0 | 0 | 0.9974 | 0.0046 | 0 | 0 | True | True |
| nvidia | Distill-Any-Depth-Base | 512 | [294, 518] | 21.87 | 95.38 | 97.30 | 4.45x | 1.02x | 0 | 0 | 0.9992 | 0.0050 | 0 | 0 | True | True |
| nvidia | Distill-Any-Depth-Base | 508 | [294, 504] | 26.09 | 111.70 | 124.64 | 4.78x | 1.12x | 0 | 0 | 0.9992 | 0.0060 | 0 | 0 | True | True |
| nvidia | FlashDepth-S | 508 | [294, 504] | 73.01 | 236.21 | 123.32 | 1.69x | 0.52x | 0 | 0 | 0.9887 | 0.0080 | 0 | 0 | True | True |
| amd | FlashDepth-S | 512 | [294, 518] | 120.84 | 202.48 | 126.31 | 1.05x | 0.62x | 0 | 0 | 0.3598 | 0.2395 | 0 | 0 | True | False |
| amd | Distill-Any-Depth-Small | 512 | [294, 518] | 64.44 | 83.10 | 163.51 | 2.54x | 1.97x | 0 | 0 | 0.5494 | 0.2221 | 0 | 0 | True | False |
| amd | Distill-Any-Depth-Small | 508 | [294, 504] | 54.16 | 71.77 | 187.21 | 3.46x | 2.61x | 0 | 0 | 0.5673 | 0.2030 | 0 | 0 | True | False |
| amd | Distill-Any-Depth-Base | 512 | [294, 518] | 22.11 | 36.52 | 104.09 | 4.71x | 2.85x | 0 | 0 | 0.0096 | 0.3320 | 0 | 0 | True | False |
| amd | Distill-Any-Depth-Base | 508 | [294, 504] | 21.72 | 34.53 | 86.71 | 3.99x | 2.51x | 0 | 0 | -0.1372 | 0.3725 | 0 | 0 | True | False |
| amd | FlashDepth-S | 508 | [294, 504] | 221.72 | 219.67 | 210.33 | 0.95x | 0.96x | 0 | 0 | 0.5204 | 0.2091 | 0 | 0 | True | False |

## Depth map comparison

![FP32 versus INT8 depth maps](depth_comparison_contact_sheet.jpg)

## GUI precision selector

![Precision dropdown](gui_precision_dropdown.png)
