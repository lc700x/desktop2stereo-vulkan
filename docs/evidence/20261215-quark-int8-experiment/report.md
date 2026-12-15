# AMD Quark INT8 Experiment: MIGraphX and TensorRT

## Scope

This isolated experiment evaluates AMD Quark standard INT8 Q/DQ ONNX graphs for `DepthPro2-B` @ 512 and `Distill-Any-Depth-Base` @ 518 on AMD MIGraphX (RX 9060 XT) and NVIDIA TensorRT (RTX 5070 Ti). Production precision profiles, the GUI, and PR #12 are not modified.

Quark calibrates on the 10 bundled calibration samples; inference runs only on the GPU. The pure INT8 QDQ graph is compiled directly by MIGraphX/TensorRT without a second quantizer pass. Remaining non-QDQ float operations are lowered to FP16. If pure INT8 fails quality or compilation, an INT8+FP16 mixed variant excludes only attention-core MatMul/Gemm nodes around Softmax. AMD/MIGraphX uses per-tensor weight scales because MIGraphX 0.1.2 simplify_qdq cannot broadcast per-channel weight scales; NVIDIA/TensorRT uses per-channel weight scales.

## Environment

| Platform | GPU | Runtime | Torch | Accelerator |
|---|---|---|---|---|
| AMD | AMD Radeon RX 9060 XT | migraphx_rocm | `2.11.0+rocm10.1.0a20260822` | MIGraphX 0.1.2 |
| NVIDIA | NVIDIA GeForce RTX 5070 Ti | tensorrt_native | `2.11.0+cu128` | TensorRT 10.14.1.48.post1 |

## Reproduction

The experiment is isolated from production settings and writes intermediate exports to `outputs/quark-int8-experiment-cache/` until the report stage. The isolated Quark environment should use AMD Quark 0.14 and must not be installed into the application Python environment.

```powershell
python scripts/benchmark/run_quark_int8_experiment.py prepare
python scripts/benchmark/run_quark_int8_experiment.py quantize --quark-python <quark-venv>/Scripts/python.exe --granularity all
python scripts/benchmark/run_quark_int8_experiment.py benchmark --platform amd --quark-python <quark-venv>/Scripts/python.exe
python scripts/benchmark/run_quark_int8_experiment.py benchmark --platform nvidia --quark-python <quark-venv>/Scripts/python.exe
python scripts/benchmark/run_quark_int8_experiment.py report --cleanup-cache
```

- `prepare` exports FP32/FP16 ONNX graphs at 512 for `DepthPro2-B` and 518 for `Distill-Any-Depth-Base`, then creates the 10-sample calibration archive.
- `quantize` runs AMD Quark standard symmetric INT8 Q/DQ in the isolated environment; no custom MX/BFP operators are used.
- `benchmark` compiles the prequantized QDQ graph directly on MIGraphX or TensorRT, rejects CPU fallback, validates finite/non-zero depth, and records timing, quality, and visual evidence.
- `report --cleanup-cache` aggregates results and removes the experimental cache directory when requested.

## Implementation Summary

- `migraphx_quantization.py` validates prequantized Q/DQ graphs fail-closed: standard domains only, constant finite positive scales, valid INT8/UINT8 zero points, and real Q/DQ-backed compute operations.
- `providers/amd/migraphx.py` accepts prequantized QDQ ONNX directly, skips the destructive MIGraphX FP16 post-pass, and verifies compiled `quant_convolution` / `quant_dot` kernels.
- `providers/nvidia/tensorrt_native.py` accepts prequantized QDQ ONNX without ModelOpt/ORT re-quantization, verifies imported Q/DQ layers, and uses INT8 + `OBEY_PRECISION_CONSTRAINTS` without the FP16 builder flag for explicit QDQ graphs.
- `scripts/benchmark/quark_quantize_onnx.py` and `scripts/benchmark/run_quark_int8_experiment.py` implement isolated quantization, GPU-only benchmarking, quality gates, and portable evidence generation.
- Production precision profiles, `gpu_precision_validation.json`, the GUI precision menu, and PR #12 are intentionally unchanged by this experiment.

## Key Findings

- All Quark QDQ variants executed on GPU with zero NaN/Inf and zero zero-valued depth samples. MIGraphX verification confirmed real INT8 kernels (`quant_convolution` / `quant_dot`); TensorRT imported the Q/DQ layers.
- TensorRT explicit QDQ correctness fix: enabling `BuilderFlag.FP16` together with explicit Q/DQ layers corrupted mixed graphs on TensorRT 10.14. For explicit QDQ builds, INT8 + `OBEY_PRECISION_CONSTRAINTS` without the FP16 builder flag preserved the graph semantics and substantially improved Distill Base mixed quality (Spearman 0.16 -> 0.96).
- MIGraphX compatibility: per-channel weight scales fail `simplify_qdq` on MIGraphX 0.1.2; per-tensor weight scales compile to genuine INT8 kernels. A MIGraphX FP16 post-pass also strips zero points and disables QDQ fusion, so non-QDQ FP16 lowering must happen in ONNX.
- Quality gate outcome: no Quark INT8 or attention-excluded mixed variant passed all gates. Dense-texture `suolve.png` exposed strong INT8 detail noise (noise ratio > 1.2) and low boundary F1. Even FP16 on TensorRT failed the strict boundary-F1 gate on that sample while retaining near-perfect Spearman/NMAE, so the boundary metric is the limiting factor there.
- Production recommendation: do not promote Quark INT8 yet. Keep the TensorRT explicit-QDQ flag fix; further work should target per-channel weights on a fixed MIGraphX and selective decoder/conv fallback rather than attention-only exclusion.

## Summary

| Platform | Model | Mode | Weight | Status | FPS | Mean ms | P95 ms | P99 ms | Spearman | NMAE | Boundary F1 | Noise ratio | Quality | Speed gate | Classification |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| AMD | DepthPro2-B | FP32 | - | ok | 39.88 | 25.08 | 32.05 | 32.22 | - | - | - | - | pass | n/a | baseline |
| AMD | DepthPro2-B | FP16 | - | failed | - | - | - | - | - | - | - | - | fail | n/a | failed |
| AMD | DepthPro2-B | Legacy INT8 | - | quality_failed | 64.32 | 15.55 | 18.40 | - | -0.3958 | 0.4727 | 0.1352 | 0.9050 | fail | fail | quality_failed |
| AMD | DepthPro2-B | Quark INT8 | tensor | quality_failed | 123.92 | 8.07 | 8.33 | 8.97 | 0.6143 | 0.1278 | 0.3319 | 1.6451 | fail | fail | quality_failed |
| AMD | DepthPro2-B | Quark INT8 + FP16 mixed | tensor | quality_failed | 136.27 | 7.34 | 7.68 | 7.88 | 0.4181 | 0.1727 | 0.2928 | 1.5677 | fail | fail | quality_failed |
| AMD | Distill-Any-Depth-Base | FP32 | - | ok | 33.83 | 29.56 | 40.37 | 40.65 | - | - | - | - | pass | n/a | baseline |
| AMD | Distill-Any-Depth-Base | FP16 | - | ok | 107.92 | 9.27 | 10.23 | 10.49 | 1.0000 | 0.0009 | 0.9625 | 0.0166 | pass | n/a | baseline |
| AMD | Distill-Any-Depth-Base | Legacy INT8 | - | unsupported | - | - | - | - | - | - | - | - | fail | fail | unsupported |
| AMD | Distill-Any-Depth-Base | Quark INT8 | tensor | quality_failed | 100.54 | 9.95 | 10.40 | 10.59 | 0.7657 | 0.1109 | 0.4400 | 1.8863 | fail | fail | quality_failed |
| AMD | Distill-Any-Depth-Base | Quark INT8 + FP16 mixed | tensor | quality_failed | 115.18 | 8.68 | 9.14 | 9.21 | 0.9664 | 0.0503 | 0.5159 | 0.5341 | fail | fail | quality_failed |
| NVIDIA | Distill-Any-Depth-Base | FP32 | - | ok | 114.22 | 8.76 | 9.43 | 9.64 | - | - | - | - | pass | n/a | baseline |
| NVIDIA | Distill-Any-Depth-Base | FP16 | - | quality_failed | 257.40 | 3.89 | 4.41 | 17.69 | 1.0000 | 0.0016 | 0.8613 | 0.0384 | fail | n/a | quality_failed |
| NVIDIA | Distill-Any-Depth-Base | Legacy INT8 | - | ok | 53.20 | 18.80 | 36.07 | - | 0.9718 | 0.0264 | 0.2076 | - | pass | fail | quality_pass_no_speed_gain |
| NVIDIA | Distill-Any-Depth-Base | Quark INT8 | channel | quality_failed | 177.01 | 5.65 | 6.20 | 6.29 | 0.6626 | 0.1286 | 0.3439 | 1.5311 | fail | fail | quality_failed |
| NVIDIA | Distill-Any-Depth-Base | Quark INT8 + FP16 mixed | channel | quality_failed | 180.15 | 5.55 | 6.01 | 6.03 | 0.9633 | 0.0539 | 0.5058 | 0.6110 | fail | fail | quality_failed |
| NVIDIA | DepthPro2-B | FP32 | - | ok | 134.41 | 7.44 | 8.08 | 8.36 | - | - | - | - | pass | n/a | baseline |
| NVIDIA | DepthPro2-B | FP16 | - | quality_failed | 315.85 | 3.17 | 3.77 | 3.83 | 0.9244 | 0.0671 | 0.6226 | 0.3356 | fail | n/a | quality_failed |
| NVIDIA | DepthPro2-B | Legacy INT8 | - | failed | - | - | - | - | - | - | - | - | fail | fail | failed |
| NVIDIA | DepthPro2-B | Quark INT8 | channel | quality_failed | 219.36 | 4.56 | 5.22 | 5.28 | 0.7466 | 0.1284 | 0.1825 | 1.6836 | fail | fail | quality_failed |
| NVIDIA | DepthPro2-B | Quark INT8 + FP16 mixed | channel | quality_failed | 226.03 | 4.42 | 4.92 | 5.25 | 0.5159 | 0.1744 | 0.2102 | 1.2125 | fail | fail | quality_failed |

## Quantization Details

| Platform | Model | Mode | Weight | Q nodes | DQ nodes | Scales | Quantized compute ops | Excluded attention MatMuls | MIGraphX kernels | Build s | Engine MB | Peak VRAM MB |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| AMD | DepthPro2-B | Quark INT8 | tensor | 217 | 296 | 513 | 106 | 0 | conv=31, dot=72 | 80.31 | 100.1 | 237.00 |
| AMD | DepthPro2-B | Quark INT8 + FP16 mixed | tensor | 145 | 224 | 369 | 82 | 24 | conv=31, dot=48 | 63.04 | 99.8 | 42.81 |
| AMD | Distill-Any-Depth-Base | Quark INT8 | tensor | 255 | 358 | 613 | 129 | 0 | conv=31, dot=72 | 64.86 | 215.0 | 175.94 |
| AMD | Distill-Any-Depth-Base | Quark INT8 + FP16 mixed | tensor | 183 | 286 | 469 | 117 | 24 | conv=31, dot=48 | 48.93 | 214.8 | 175.94 |
| NVIDIA | Distill-Any-Depth-Base | Quark INT8 | channel | 255 | 358 | 613 | 129 | 0 | - | 27.72 | 130.1 | 194.00 |
| NVIDIA | Distill-Any-Depth-Base | Quark INT8 + FP16 mixed | channel | 183 | 286 | 469 | 117 | 24 | - | 19.69 | 129.8 | 216.00 |
| NVIDIA | DepthPro2-B | Quark INT8 | channel | 217 | 296 | 513 | 106 | 0 | - | 34.96 | 103.4 | 202.00 |
| NVIDIA | DepthPro2-B | Quark INT8 + FP16 mixed | channel | 145 | 224 | 369 | 82 | 24 | - | 20.67 | 103.2 | 200.00 |

## Visual Evidence

### AMD — DepthPro2-B

- [Depth contact sheet](contact_sheets/amd/DepthPro2-B_depth.jpg)
- [FP32 difference contact sheet](contact_sheets/amd/DepthPro2-B_diff.jpg)
- FP32: [representative depth map](visuals/amd/DepthPro2-B/fp32/sea_depth.png)
- Quark INT8 (tensor weights): [representative depth map](visuals/amd/DepthPro2-B/quark_int8/sea_depth.png)
- Quark INT8 + FP16 mixed (tensor weights): [representative depth map](visuals/amd/DepthPro2-B/quark_int8_mixattn/sea_depth.png)

### AMD — Distill-Any-Depth-Base

- [Depth contact sheet](contact_sheets/amd/Distill-Any-Depth-Base_depth.jpg)
- [FP32 difference contact sheet](contact_sheets/amd/Distill-Any-Depth-Base_diff.jpg)
- FP32: [representative depth map](visuals/amd/Distill-Any-Depth-Base/fp32/sea_depth.png)
- FP16: [representative depth map](visuals/amd/Distill-Any-Depth-Base/fp16/sea_depth.png)
- Quark INT8 (tensor weights): [representative depth map](visuals/amd/Distill-Any-Depth-Base/quark_int8/sea_depth.png)
- Quark INT8 + FP16 mixed (tensor weights): [representative depth map](visuals/amd/Distill-Any-Depth-Base/quark_int8_mixattn/sea_depth.png)

### NVIDIA — Distill-Any-Depth-Base

- [Depth contact sheet](contact_sheets/nvidia/Distill-Any-Depth-Base_depth.jpg)
- [FP32 difference contact sheet](contact_sheets/nvidia/Distill-Any-Depth-Base_diff.jpg)
- FP32: [representative depth map](visuals/nvidia/Distill-Any-Depth-Base/fp32/sea_depth.png)
- FP16: [representative depth map](visuals/nvidia/Distill-Any-Depth-Base/fp16/sea_depth.png)
- Quark INT8 (channel weights): [representative depth map](visuals/nvidia/Distill-Any-Depth-Base/quark_int8/sea_depth.png)
- Quark INT8 + FP16 mixed (channel weights): [representative depth map](visuals/nvidia/Distill-Any-Depth-Base/quark_int8_mixattn/sea_depth.png)

### NVIDIA — DepthPro2-B

- [Depth contact sheet](contact_sheets/nvidia/DepthPro2-B_depth.jpg)
- [FP32 difference contact sheet](contact_sheets/nvidia/DepthPro2-B_diff.jpg)
- FP32: [representative depth map](visuals/nvidia/DepthPro2-B/fp32/sea_depth.png)
- FP16: [representative depth map](visuals/nvidia/DepthPro2-B/fp16/sea_depth.png)
- Quark INT8 (channel weights): [representative depth map](visuals/nvidia/DepthPro2-B/quark_int8/sea_depth.png)
- Quark INT8 + FP16 mixed (channel weights): [representative depth map](visuals/nvidia/DepthPro2-B/quark_int8_mixattn/sea_depth.png)

## Quality and Speed Gates

- Quality: finite output, zero NaN/Inf and zero-valued depth samples, Spearman ≥ 0.98, normalized MAE ≤ 0.05, boundary F1 ≥ 0.85, detail-noise ratio ≤ 0.35.
- Speed: ≥ 1.10× FPS and P95 latency ≤ 1.05× the effective FP16 baseline. If FP16 fails quality or compilation, FP32 is used as the effective baseline and recorded as such.
- GPU-only: all inference tensors and engines execute on the GPU; CPU fallback is rejected.

## Classification

- `production_candidate`: quality and speed gates both pass.
- `quality_pass_no_speed_gain`: quality passes, but the speed gate does not pass.
- `quality_failed`: the model ran but failed NaN/zero/quality gates.
- `failed` / `quantize_failed`: compilation or quantization failed; no fallback was attempted.

## Cleanup and Retention

The experiment keeps only the final evidence directory in the repository. The repository-side experimental cache (`outputs/quark-int8-experiment-cache/`) and the isolated Quark virtual environment are removed after the run. The lab-machine cleanup scope is:

- temporary ONNX/ONNX-data model exports and test model directories created during export, calibration, and benchmarking;
- MIGraphX/ROCm compiler temporary directories (`comgr-*`), `main-gfx1200-*.hipi*` intermediates, and pytest temporary directories;
- the Desktop2Stereo pip cache and Hugging Face model cache.

Retain only this evidence directory: 92 files, 7.5 MiB total, containing the report, JSON/CSV results, depth maps, difference maps, and contact sheets. Machine-specific paths, user-installed SDKs/drivers, and unrelated application caches are outside the cleanup scope.

## Notes

- Production legacy INT8 values shown as `reference_only` are read from the existing `gpu_precision_validation.json`; they are not production changes.
- The Quark experiment does not modify `gpu_precision_validation.json`, the GUI precision menu, or PR #12.
- [TensorRT explicit-QDQ flag diagnostic](tensorrt_qdq_flag_diagnostic.json)

