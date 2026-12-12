# GPU Precision Matrix Report

This report covers the registered Desktop2Stereo depth model matrix. The FP16 run is the reference baseline; accelerated modes are accepted only when their inference remains on the GPU, label the requested precision, and pass finite/zero/quality gates.

- Planned models per platform: nvidia=1
- Run status: complete
- Available/unavailable/failed model entries: nvidia=1/0/0
- Evaluated rows: 2 (quantized rows: 1)
- Rows with NaN/Inf/zero failures: 0
- Rows with explicit fallback errors: 0
- Deployed rows rejecting GPU-only inference: 0
- Unsupported requested rows: 0
- Rows with quality-gate failures: 0
- Base/Large, DA3, Video-Depth, and Metric acceptance models passed: 0/0
- Quality gate: Spearman >= 0.90 and normalized MAE <= 0.10 against FP16.
- Benchmark protocol: nvidia warmup=10, iterations=50, temporal_frames=8.

## Coverage

| Platform | Planned models | Available | Unavailable | Passed models | Failed models | Mode rows |
|---|---:|---:|---:|---:|---:|---:|
| nvidia | 1 | 1 | 0 | 1 | 0 | 2 |

## Environment

| Platform | GPU | Architecture | Torch | Accelerator |
|---|---|---|---|---|
| nvidia | NVIDIA GeForce RTX 5070 Ti | sm_120 | 2.11.0+cu128 | 10.14.1.48.post1 |

## Precision exposure

| Platform | Model | Exposed precision modes |
|---|---|---|
| nvidia | FlashDepth-S | FP16, INT8 |

## Base/Large, DA3, Video-Depth, and Metric acceptance

A model passes this ledger only when FP16 and every exposed accelerated mode report `ok`; unsupported formats remain visible and do not count as a pass.

| Platform | Model | FP16 | INT8 | FP8 | INT4 | MXFP4 | Accelerated pass |
|---|---|---|---|---|---|---|---|

## Performance and validity

| Platform | Model | Precision | Status | FPS | FP16 FPS ratio | Mean ms | Median ms | P90 ms | P95 ms | P99 ms | Build/load ms | Peak VRAM MB | Spearman | NMAE | RMSE | Boundary F1 | NaN/Inf | Zeros |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nvidia | FlashDepth-S | fp16 | ok | 1702.95 | 1.00x | 0.59 | 0.32 | 0.93 | 1.56 | 2.59 | 24557.8 | 50.3 | n/a | n/a | n/a | n/a | 0 | 0 |
| nvidia | FlashDepth-S | int8 | ok | 2062.80 | 1.21x | 0.48 | 0.32 | 0.86 | 1.12 | 1.82 | 30018.9 | 386.5 | 0.9698 | 0.0128 | 0.0200 | 0.9271 | 0 | 0 |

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
