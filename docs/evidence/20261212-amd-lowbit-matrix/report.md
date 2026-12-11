# GPU Precision Matrix Report

This report covers the registered Desktop2Stereo depth model matrix. The FP16 run is the reference baseline; accelerated modes are accepted only when their inference remains on the GPU, label the requested precision, and pass finite/zero/quality gates.

- Planned models per platform: amd=5
- Run status: complete
- Available/unavailable/failed model entries: amd=5/0/0
- Evaluated rows: 15 (quantized rows: 10)
- Rows with NaN/Inf/zero failures: 0
- Rows with explicit fallback errors: 0
- Unsupported requested rows: 5
- Rows with quality-gate failures: 0
- Quality gate: Spearman >= 0.90 and normalized MAE <= 0.10 against FP16.
- Benchmark protocol: amd warmup=10, iterations=50, temporal_frames=8.

## Coverage

| Platform | Planned models | Available | Unavailable | Passed models | Failed models | Mode rows |
|---|---:|---:|---:|---:|---:|---:|
| amd | 5 | 5 | 0 | 5 | 0 | 15 |

## Environment

| Platform | GPU | Architecture | Torch | Accelerator |
|---|---|---|---|---|
| amd | AMD Radeon RX 9060 XT | gfx1200 | 2.11.0+rocm10.1.0a20260822 | 0.1.2 |

## Precision exposure

| Platform | Model | Exposed precision modes |
|---|---|---|
| amd | Distill-Any-Depth-Small | FP16, INT4 |
| amd | Distill-Any-Depth-Base | FP16, INT4 |
| amd | Distill-Any-Depth-Large | FP16, INT4 |
| amd | Depth-Anything-V2-Small | FP16, INT4 |
| amd | FlashDepth-S | FP16, INT4 |

## Performance and validity

| Platform | Model | Precision | Status | FPS | FP16 FPS ratio | Mean ms | Median ms | P90 ms | P95 ms | P99 ms | Build/load ms | Peak VRAM MB | Spearman | NMAE | RMSE | Boundary F1 | NaN/Inf | Zeros |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| amd | Distill-Any-Depth-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Small | fp16 | ok | 145.35 | 1.00x | 6.88 | 7.61 | 7.89 | 7.96 | 8.07 | 118083.7 | 87.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Small | int4 | ok | 59.04 | 0.41x | 16.94 | 16.95 | 17.18 | 17.20 | 17.27 | 79339.0 | 238.2 | 0.9953 | 0.0253 | 0.0393 | 0.9231 | 0 | 0 |
| amd | Distill-Any-Depth-Base | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Base | fp16 | ok | 88.36 | 1.00x | 11.32 | 11.32 | 11.46 | 11.48 | 13.20 | 123102.2 | 87.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Base | int4 | ok | 22.93 | 0.26x | 43.62 | 43.60 | 43.90 | 43.97 | 44.07 | 85878.7 | 564.7 | 0.9968 | 0.0109 | 0.0156 | 0.9473 | 0 | 0 |
| amd | Distill-Any-Depth-Large | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Large | fp16 | ok | 33.85 | 1.00x | 29.54 | 29.54 | 29.78 | 29.81 | 29.88 | 105027.9 | 87.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Distill-Any-Depth-Large | int4 | ok | 10.06 | 0.30x | 99.38 | 96.79 | 106.85 | 115.97 | 126.80 | 160213.1 | 1554.7 | 0.9990 | 0.0071 | 0.0101 | 0.9764 | 0 | 0 |
| amd | Depth-Anything-V2-Small | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Small | fp16 | ok | 144.48 | 1.00x | 6.92 | 7.54 | 7.70 | 7.75 | 7.87 | 116017.1 | 87.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | Depth-Anything-V2-Small | int4 | ok | 57.98 | 0.40x | 17.25 | 17.26 | 17.46 | 17.56 | 17.72 | 77751.5 | 238.4 | 0.9911 | 0.0225 | 0.0315 | 0.9052 | 0 | 0 |
| amd | FlashDepth-S | mxfp4 | unsupported | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | FlashDepth-S | fp16 | ok | 1450.13 | 1.00x | 0.69 | 0.64 | 0.96 | 1.07 | 1.11 | 109031.8 | 124.9 | n/a | n/a | n/a | n/a | 0 | 0 |
| amd | FlashDepth-S | int4 | ok | 496.37 | 0.34x | 2.01 | 1.96 | 2.23 | 2.43 | 2.54 | 81299.1 | 266.6 | 0.9717 | 0.0296 | 0.0558 | 0.8904 | 0 | 0 |

## Fail-closed findings

- `amd/Distill-Any-Depth-Small/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization
- `amd/Distill-Any-Depth-Base/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization
- `amd/Distill-Any-Depth-Large/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization
- `amd/Depth-Anything-V2-Small/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization
- `amd/FlashDepth-S/mxfp4`: MIGraphX MXFP4 weight-constant probe was numerically identical to FP32; the GPU target optimized away weight quantization

## Depth map evidence

![FP16 versus quantized depth maps](depth_precision_contact_sheet.jpg)

## Evidence

- Per-model depth and diff maps: `visuals/<platform>/<model>/<long_edge>/`.
- Raw resumable state: `state-<platform>.json`.
- Machine-readable results: `results.json` and `results.csv`.
- NVIDIA INT8 uses symmetric Conv-only Q/DQ quantization; attention and normalization remain floating point.
- AMD INT4 and MXFP4 are weight-only MIGraphX storage formats. Activations and attention remain floating point; they are not reported as native INT4/FP4 tensor-core compute.
- AMD MXFP4 is exposed only when a GPU runtime probe proves that quantization is active and numerically distinct from the FP32 graph.
- Unsupported or unavailable models are represented explicitly and are not reported as passing.
