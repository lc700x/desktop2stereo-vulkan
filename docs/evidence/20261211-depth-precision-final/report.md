# FP8 and INT8 Depth Quantization Report

FP32, FP16, FP8, and INT8 depth inference were compared at requested 16:9 long edges 512 and 508.
Actual patch-aligned input sizes may differ and are recorded per row.

- Evaluated pairs: 43
- Planned pairs: 252
- Pending/unreported pairs: 209
- Run status: partial
- Platform coverage: nvidia 36/126 pairs; amd 7/126 pairs.
- Accepted FP8 results: 39
- Accepted INT8 results: 13
- FP8 structural validity: 42/42 evaluated finite with no zero values.
- INT8 structural validity: 13/13 evaluated finite with no zero values.
- FP16 validity: 12/12 evaluated finite with no zero values.
- Maximum FP8 nonfinite samples: 0; maximum zero samples: 0.
- Maximum INT8 nonfinite samples: 0; maximum zero samples: 0.
- Maximum FP16 nonfinite samples: 0; maximum zero samples: 0.
- Acceptance gate: any FPS improvement, Spearman >= 0.90, normalized MAE <= 0.10, no NaN/Inf/zero depth.
- AMD INT8 uses offline ONNX Runtime QLinearConv quantization on a true FP32 source; attention/MatMul layers stay float32 and are validated against FP32 before acceptance.
- AMD FP8 uses MIGraphX `quantize_fp8` from the true FP32 source. Builds that fail the depth-quality gate are rejected rather than reported as valid.
- TensorRT FP16 builds allow TF32 for layers that cannot remain safely in FP16.
- Final normalized depth is finite and clamped to a strictly positive minimum, eliminating zero-valued far-plane samples.
- Per-pair evidence: `visuals/<platform>/<model>/<long_edge>/fp32_depth.png`, `fp16_depth.png`, `fp8_depth.png`, `fp8_diff.png`, `int8_depth.png`, and `int8_diff.png`.

## Coverage and limitations

- nvidia: 36/126 planned pairs evaluated; 33 FP8 and 6 INT8 results accepted.
- amd: 7/126 planned pairs evaluated; 6 FP8 and 7 INT8 results accepted.
- The AMD INT8 implementation is model-generic: every Conv-based registry model uses the same true-FP32 QLinearConv path, while attention and MatMul remain floating point.
- Full registry validation is incomplete: 209 planned pairs have no end-to-end quality result yet. Unlisted models must not be assumed correct until their builds pass the same finite/zero/quality/performance gate.
- The provider self-check compares the first accelerated result against true FP16, rejects nonfinite, zero-valued, or quality-regressing output, and permanently falls back to FP16.

## Environments

| Platform | GPU | Torch | Accelerator runtime |
|---|---|---|---|
| nvidia | NVIDIA GeForce RTX 2070 | 2.11.0+cu128 | 10.14.1.48.post1 |
| amd | AMD Radeon RX 9060 XT | 2.11.0+rocm10.1.0a20260822 | 0.1.2 |

## Performance

| Platform | Model | Long edge | Actual input | FP32 FPS | FP16 FPS | FP8 FPS | INT8 FPS | FP8/FP32 | FP8/FP16 | INT8/FP32 | INT8/FP16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nvidia | FlashDepth-S | 512 | [294, 518] | 50.59 | 63.17 | 204.09 | 64.32 | 4.03x | 3.23x | 1.27x | 1.02x |
| nvidia | Distill-Any-Depth-Small | 512 | [294, 518] | 62.56 | 217.09 | 117.17 | 69.72 | 1.87x | 0.54x | 1.11x | 0.32x |
| nvidia | Distill-Any-Depth-Small | 508 | [294, 504] | 70.56 | 85.88 | 85.24 | 73.25 | 1.21x | 0.99x | 1.04x | 0.85x |
| nvidia | Distill-Any-Depth-Base | 512 | [294, 518] | 21.87 | 95.38 | 93.10 | 97.30 | 4.26x | 0.98x | 4.45x | 1.02x |
| nvidia | Distill-Any-Depth-Base | 508 | [294, 504] | 26.09 | 111.70 | 110.76 | 124.64 | 4.25x | 0.99x | 4.78x | 1.12x |
| nvidia | FlashDepth-S | 508 | [294, 504] | 73.01 | 236.21 | 83.40 | 123.32 | 1.14x | 0.35x | 1.69x | 0.52x |
| nvidia | Distill-Any-Depth-Large | 512 | [294, 518] | 7.41 | n/a | 34.11 | n/a | 4.60x | n/a | n/a | n/a |
| nvidia | Distill-Any-Depth-Large | 508 | [294, 504] | 7.81 | n/a | 32.46 | n/a | 4.15x | n/a | n/a | n/a |
| nvidia | Depth-Anything-V2-Small | 512 | [294, 518] | 69.04 | n/a | 222.48 | n/a | 3.22x | n/a | n/a | n/a |
| nvidia | Depth-Anything-V2-Small | 508 | [294, 504] | 81.26 | n/a | 260.85 | n/a | 3.21x | n/a | n/a | n/a |
| nvidia | Depth-Anything-V2-Base | 512 | [294, 518] | 21.63 | n/a | 94.26 | n/a | 4.36x | n/a | n/a | n/a |
| nvidia | Depth-Anything-V2-Base | 508 | [294, 504] | 25.51 | n/a | 114.65 | n/a | 4.49x | n/a | n/a | n/a |
| nvidia | Depth-Anything-V2-Large | 512 | [294, 518] | 7.17 | n/a | 34.11 | n/a | 4.76x | n/a | n/a | n/a |
| nvidia | Depth-Anything-V2-Large | 508 | [294, 504] | 7.92 | n/a | 36.64 | n/a | 4.63x | n/a | n/a | n/a |
| nvidia | InfiniDepth-Small | 512 | [288, 512] | 3.35 | n/a | 47.38 | n/a | 14.14x | n/a | n/a | n/a |
| nvidia | InfiniDepth-Small | 508 | [288, 512] | 3.86 | n/a | 49.19 | n/a | 12.74x | n/a | n/a | n/a |
| nvidia | InfiniDepth-SmallPlus | 512 | [288, 512] | 14.96 | n/a | 70.85 | n/a | 4.74x | n/a | n/a | n/a |
| nvidia | InfiniDepth-SmallPlus | 508 | [288, 512] | 14.96 | n/a | 70.22 | n/a | 4.69x | n/a | n/a | n/a |
| nvidia | InfiniDepth-Base | 512 | [288, 512] | n/a | n/a | 47.76 | n/a | n/a | n/a | n/a | n/a |
| nvidia | InfiniDepth-Base | 508 | [288, 512] | 9.49 | n/a | 47.08 | n/a | 4.96x | n/a | n/a | n/a |
| nvidia | InfiniDepth-Large | 512 | [288, 512] | n/a | n/a | 26.51 | n/a | n/a | n/a | n/a | n/a |
| nvidia | InfiniDepth-Large | 508 | [288, 512] | 5.47 | n/a | 26.52 | n/a | 4.85x | n/a | n/a | n/a |
| nvidia | ZipDepth-Base | 512 | [512, 896] | 47.17 | n/a | 281.71 | n/a | 5.97x | n/a | n/a | n/a |
| nvidia | ZipDepth-Base | 508 | [512, 896] | 46.84 | n/a | 164.27 | n/a | 3.51x | n/a | n/a | n/a |
| nvidia | ZipDepth-Small | 512 | [512, 896] | 162.23 | n/a | 307.06 | n/a | 1.89x | n/a | n/a | n/a |
| nvidia | ZipDepth-Small | 508 | [512, 896] | 152.21 | n/a | 306.42 | n/a | 2.01x | n/a | n/a | n/a |
| nvidia | Video-Depth-Anything-Small | 512 | [294, 518] | 69.90 | n/a | 66.09 | n/a | 0.95x | n/a | n/a | n/a |
| nvidia | Video-Depth-Anything-Small | 508 | [294, 504] | 66.12 | n/a | 88.11 | n/a | 1.33x | n/a | n/a | n/a |
| nvidia | Video-Depth-Anything-Base | 512 | [294, 518] | 21.29 | n/a | 95.09 | n/a | 4.47x | n/a | n/a | n/a |
| nvidia | Video-Depth-Anything-Base | 508 | [294, 504] | 24.24 | n/a | 116.04 | n/a | 4.79x | n/a | n/a | n/a |
| nvidia | Video-Depth-Anything-Large | 512 | [294, 518] | 7.36 | n/a | 34.73 | n/a | 4.72x | n/a | n/a | n/a |
| nvidia | Video-Depth-Anything-Large | 508 | [294, 504] | 7.98 | n/a | 30.95 | n/a | 3.88x | n/a | n/a | n/a |
| nvidia | DA3-SMALL | 512 | [294, 518] | 64.11 | n/a | 111.28 | n/a | 1.74x | n/a | n/a | n/a |
| nvidia | DA3-SMALL | 508 | [294, 504] | 35.64 | n/a | 97.45 | n/a | 2.73x | n/a | n/a | n/a |
| nvidia | DA3-BASE | 512 | [294, 518] | 19.83 | n/a | 80.20 | n/a | 4.04x | n/a | n/a | n/a |
| nvidia | DA3-BASE | 508 | [294, 504] | 23.13 | n/a | 82.74 | n/a | 3.58x | n/a | n/a | n/a |
| amd | FlashDepth-S | 512 | [294, 518] | 70.29 | 83.59 | 124.83 | 80.41 | 1.78x | 1.49x | 1.14x | 0.96x |
| amd | FlashDepth-S | 508 | [294, 504] | 73.55 | 84.70 | 121.66 | 85.13 | 1.65x | 1.44x | 1.16x | 1.01x |
| amd | Distill-Any-Depth-Small | 512 | [294, 518] | 65.50 | 81.58 | 119.52 | 77.33 | 1.82x | 1.47x | 1.18x | 0.95x |
| amd | Distill-Any-Depth-Small | 508 | [294, 504] | 68.09 | 69.43 | 138.67 | 74.52 | 2.04x | 2.00x | 1.09x | 1.07x |
| amd | Distill-Any-Depth-Base | 512 | [294, 518] | 23.77 | 26.40 | 81.70 | 36.01 | 3.44x | 3.09x | 1.52x | 1.36x |
| amd | Distill-Any-Depth-Base | 508 | [294, 504] | 25.40 | 33.31 | 71.79 | 34.14 | 2.83x | 2.16x | 1.34x | 1.02x |
| amd | Distill-Any-Depth-Large | 512 | [294, 518] | 9.17 | n/a | n/a | 11.45 | n/a | n/a | 1.25x | n/a |

## Quality and validity

| Platform | Model | Long edge | FP8 Spearman | FP8 NMAE | FP8 NaN/Inf | FP8 Zeros | FP8 Valid | FP8 Accepted | INT8 Spearman | INT8 NMAE | INT8 NaN/Inf | INT8 Zeros | INT8 Valid | INT8 Accepted |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|:---:|:---:|
| nvidia | FlashDepth-S | 512 | 1.0000 | 0.0009 | 0 | 0 | True | True | 0.9833 | 0.0101 | 0 | 0 | True | True |
| nvidia | Distill-Any-Depth-Small | 512 | 1.0000 | 0.0005 | 0 | 0 | True | True | 0.9975 | 0.0050 | 0 | 0 | True | True |
| nvidia | Distill-Any-Depth-Small | 508 | 1.0000 | 0.0003 | 0 | 0 | True | True | 0.9974 | 0.0046 | 0 | 0 | True | True |
| nvidia | Distill-Any-Depth-Base | 512 | 1.0000 | 0.0010 | 0 | 0 | True | True | 0.9992 | 0.0050 | 0 | 0 | True | True |
| nvidia | Distill-Any-Depth-Base | 508 | 1.0000 | 0.0008 | 0 | 0 | True | True | 0.9992 | 0.0060 | 0 | 0 | True | True |
| nvidia | FlashDepth-S | 508 | 1.0000 | 0.0004 | 0 | 0 | True | True | 0.9887 | 0.0080 | 0 | 0 | True | True |
| nvidia | Distill-Any-Depth-Large | 512 | 1.0000 | 0.0006 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Distill-Any-Depth-Large | 508 | 1.0000 | 0.0005 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Depth-Anything-V2-Small | 512 | 1.0000 | 0.0009 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Depth-Anything-V2-Small | 508 | 1.0000 | 0.0010 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Depth-Anything-V2-Base | 512 | 1.0000 | 0.0008 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Depth-Anything-V2-Base | 508 | 1.0000 | 0.0007 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Depth-Anything-V2-Large | 512 | 1.0000 | 0.0014 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Depth-Anything-V2-Large | 508 | 1.0000 | 0.0011 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | InfiniDepth-Small | 512 | 1.0000 | 0.0009 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | InfiniDepth-Small | 508 | 1.0000 | 0.0007 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | InfiniDepth-SmallPlus | 512 | 0.9577 | 0.0285 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | InfiniDepth-SmallPlus | 508 | 0.9429 | 0.0275 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | InfiniDepth-Base | 512 | n/a | n/a | 0 | 0 | True | False | n/a | n/a | None | None | None | None |
| nvidia | InfiniDepth-Base | 508 | 0.9957 | 0.0051 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | InfiniDepth-Large | 512 | n/a | n/a | 0 | 0 | True | False | n/a | n/a | None | None | None | None |
| nvidia | InfiniDepth-Large | 508 | 1.0000 | 0.0004 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | ZipDepth-Base | 512 | 1.0000 | 0.0007 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | ZipDepth-Base | 508 | 1.0000 | 0.0007 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | ZipDepth-Small | 512 | 1.0000 | 0.0010 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | ZipDepth-Small | 508 | 1.0000 | 0.0014 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Video-Depth-Anything-Small | 512 | 1.0000 | 0.0011 | 0 | 0 | True | False | n/a | n/a | None | None | None | None |
| nvidia | Video-Depth-Anything-Small | 508 | 1.0000 | 0.0011 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Video-Depth-Anything-Base | 512 | 1.0000 | 0.0010 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Video-Depth-Anything-Base | 508 | 1.0000 | 0.0012 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Video-Depth-Anything-Large | 512 | 1.0000 | 0.0012 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | Video-Depth-Anything-Large | 508 | 1.0000 | 0.0006 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | DA3-SMALL | 512 | 0.9999 | 0.0014 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | DA3-SMALL | 508 | 0.9999 | 0.0014 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | DA3-BASE | 512 | 0.9999 | 0.0014 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| nvidia | DA3-BASE | 508 | 0.9955 | 0.0100 | 0 | 0 | True | True | n/a | n/a | None | None | None | None |
| amd | FlashDepth-S | 512 | 0.9509 | 0.0750 | 0 | 0 | True | True | 0.9931 | 0.0052 | 0 | 0 | True | True |
| amd | FlashDepth-S | 508 | 0.9678 | 0.0632 | 0 | 0 | True | True | 0.9935 | 0.0054 | 0 | 0 | True | True |
| amd | Distill-Any-Depth-Small | 512 | 0.9722 | 0.0560 | 0 | 0 | True | True | 0.9986 | 0.0051 | 0 | 0 | True | True |
| amd | Distill-Any-Depth-Small | 508 | 0.9740 | 0.0581 | 0 | 0 | True | True | 0.9985 | 0.0051 | 0 | 0 | True | True |
| amd | Distill-Any-Depth-Base | 512 | 0.9839 | 0.0328 | 0 | 0 | True | True | 0.9979 | 0.0053 | 0 | 0 | True | True |
| amd | Distill-Any-Depth-Base | 508 | 0.9880 | 0.0231 | 0 | 0 | True | True | 0.9981 | 0.0051 | 0 | 0 | True | True |
| amd | Distill-Any-Depth-Large | 512 | n/a | n/a | None | None | None | None | 0.9959 | 0.0073 | 0 | 0 | True | True |

## FP8 depth map comparison

![FP32 versus FP8 depth maps](fp8_depth_comparison_contact_sheet.jpg)

## INT8 depth map comparison

![FP32 versus INT8 depth maps](depth_comparison_contact_sheet.jpg)

## GUI precision selector

![Precision dropdown](gui_precision_dropdown.png)

![FP8 selected with platform acceleration enabled](gui_precision_fp8_selected.png)

## OpenXR live validation

- Backend/profile: `rocm` / `GUI Reset Defaults`.
- Return code: 0.
- Captures/presents/observations: 712 / 286 / 43.
- Scenario errors/missing media: 0 / 0.
- Sanitized evidence: `openxr_validation_summary.json`.
