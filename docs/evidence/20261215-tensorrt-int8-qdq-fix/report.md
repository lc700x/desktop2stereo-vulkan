# TensorRT INT8 Depth Fidelity Fix — `depth-anything-outdoor-large`

## Summary

TensorRT INT8 inference for `depth-anything-outdoor-large` at 518 resolution (actual input
`294x518`) was producing noisy, structurally degraded depth maps even though the output was
finite with zero NaN/Inf and zero zero-valued samples. The issue was traced to the quantization
scope: the production INT8 build used a full-graph ModelOpt Q/DQ graph, which quantized
transformer attention/MLP and depth-head computation into INT8. The resulting per-tensor
activation error amplified into visible grain and broken depth ordering.

Switching the TensorRT INT8 path to the existing conservative symmetric Conv-only Q/DQ graph
(`quantize_onnx_int8_qdq`) fixes the depth map while keeping inference GPU-only and faster than
the FP16 baseline. TensorRT imports the explicit Q/DQ layers (58 quantize / 89 dequantize) and
the builder uses `INT8 + FP16 + OBEY_PRECISION_CONSTRAINTS` with no implicit entropy calibrator.

![FP32, FP16, full-graph INT8 before, Conv-only Q/DQ INT8 after](before_after_contact.jpg)

## Controlled benchmark

| Platform | GPU | Runtime | Model | Resolution | Input | Samples | Warmup / iterations |
|---|---|---|---:|---:|---:|---:|---:|
| NVIDIA | RTX 5070 Ti | TensorRT 10.14.1.48.post1, torch 2.11.0+cu128 | depth-anything-outdoor-large | 518 | 294x518 | 3 | 10 / 50 |

All timings were measured in one run with the same FP32 and FP16 cached engines as references.
The INT8 engine was rebuilt from its ONNX graph for this fix.

| Precision | Status | FPS | Mean latency | P95 latency | Peak VRAM | Accuracy vs FP32 | Spearman (worst) | NMAE (worst) | Boundary F1 (worst) | Noise ratio (worst) | NaN/Inf | Zeros | GPU only |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| FP32 | Reference | 33.25 | 30.08 ms | 33.52 ms | 1416 MiB | n/a | n/a | n/a | n/a | n/a | 0 | 0 | yes |
| FP16 | Baseline | 94.85 | 10.54 ms | 11.45 ms | 742 MiB | n/a | n/a | n/a | n/a | n/a | 0 | 0 | yes |
| INT8 (Conv-only Q/DQ) | **Passed** | **103.42** | **9.67 ms** | **10.03 ms** | **1638 MiB** | **98.65%** | **0.99219** | **1.3459%** | **0.93958** | **0.07122** | **0** | **0** | **yes** |

- INT8 throughput is **1.09x FP16** and **3.11x FP32** in this run.
- The INT8 quality gate passed with conservative worst-case values across all three samples:
  Spearman >= 0.98, NMAE <= 5%, Boundary F1 >= 0.85, noise ratio <= 0.35.
- Runtime validation reports `requested_precision=int8`, `executed_precision=int8`,
  `gpu_only=true`, no fallback reason, and zero host readback bytes.
- The previous full-graph ModelOpt INT8 attempt on the same model/graph produced worst-case
  Spearman `0.84536`, NMAE `19.4838%`, Boundary F1 `0.45462`, and noise ratio `0.68337`
  (quality gate failed) even though all samples were finite and nonzero. Adaptive exclusions,
  FP32 high-precision fallback, and calibrator changes did not recover an acceptable map; the
  Conv-only explicit Q/DQ graph restored it.

## GPU memory

The passing Conv-only Q/DQ INT8 path is a fidelity fix, not a VRAM optimization. In the
controlled run it measured **1638 MiB peak device usage** (resident delta / allocator peak)
versus **742 MiB for FP16** and **1416 MiB for FP32**. The INT8 engine plan is slightly smaller
on disk, about 617 MiB versus about 644 MiB for FP16, but TensorRT's runtime intermediate and
scratch allocations for the Q/DQ graph more than offset that saving. The earlier full-graph
ModelOpt INT8 diagnostic used about 1302 MiB peak VRAM with a 341 MiB engine plan, but it
failed the depth-quality gate and is not a production candidate.

## Visual check

The contact sheet above uses the same scale for both difference rows (`128/255`) so the before
and after errors can be compared directly:

- FP32 and FP16 show clean building/roof depth ordering and smooth gradients.
- Before (full-graph ModelOpt INT8) shows broad speckle, broken roof/building boundaries, and
  darkened/ambiguous background depth.
- After (Conv-only Q/DQ INT8) restores the clean structure and depth ordering. The remaining
  difference from FP32 is small and has no visible speckle or structural collapse.

The original per-precision evidence written by the benchmark is:

- `fp32_depth.png`, `fp16_depth.png`, `int8_depth.png`, `int8_diff.png` under
  `visuals/nvidia/depth-anything-outdoor-large/518/`
- `state-nvidia.json` contains the timing, quality, and provider validation records.

## Code changes

- `src/desktop2stereo/stereo_runtime/providers/nvidia/tensorrt_native.py`
  - Uses `quantize_onnx_int8_qdq` for TensorRT INT8 builds instead of full-graph ModelOpt.
  - Verifies explicit Q/DQ layers were imported by TensorRT before building, failing closed
    if none were found.
  - Uses `INT8 + FP16 + OBEY_PRECISION_CONSTRAINTS` for weak-typed TensorRT engines and avoids
    attaching an implicit entropy calibrator to explicit Q/DQ graphs.
- `tests/test_tensorrt_int8_qdq_build.py`
  - Covers explicit Q/DQ import, fail-closed behavior when Q/DQ layers are missing, and the
    FP8 builder path remaining separate.

## Tests

```text
pytest tests/test_tensorrt_int8_qdq_build.py tests/test_depth_quantization.py tests/test_tensorrt_native_output_validation.py tests/test_benchmark_precision_matrix.py -q
45 passed
```
