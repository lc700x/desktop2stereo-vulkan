# GPU Depth Precision Production Policy

This document turns the measured GPU precision matrix into a fail-closed
production policy. The machine-readable runtime profile is
`src/desktop2stereo/stereo_runtime/gpu_precision_validation.json`.

## Default

`Auto` is the GUI default precision for NVIDIA TensorRT and AMD MIGraphX. It
resolves to the first available mode classified `Recommended` in speed order
(`FP8` when the exact measured row passes, otherwise `FP16`); the runtime
applies the same capability gates, so Auto fails closed to `FP16`. `FP16`
remains the explicit default production precision and safe fallback. `FP32`
remains a compatibility option. CPU fallback is never allowed for production
depth inference.

A quantized mode is exposed in the normal GUI only when the exact combination
of GPU, architecture, model, accelerator runtime, runtime version, and depth
resolution has a measured production pass.

## Production gate

| Metric | Requirement |
|---|---:|
| Status | `ok` |
| NaN / Inf | none |
| Zero-valued depth | none |
| Precision label proof | pass |
| GPU-only proof | pass |
| Spearman correlation vs FP16 | `>= 0.98` |
| Normalized MAE vs FP16 | `<= 0.05` |
| Boundary F1 vs FP16 | `>= 0.85` |
| Candidate FPS vs FP16 | `>= 1.10x` |
| Candidate P95 latency vs FP16 | `<= 1.05x` |

Missing records, stale fingerprints, unsupported runtimes, and measured failures
hide the mode instead of falling back to an unvalidated graph.

## Measured production exposure

The strict gate accepts the following rows from the
`20261212-all-models` report on the tested NVIDIA RTX 5070 Ti (`sm_120`,
TensorRT `10.14.1.48.post1`).

| Model | Precision | FPS vs FP16 | P95 vs FP16 | Spearman | NMAE | Boundary F1 |
|---|---|---:|---:|---:|---:|---:|
| Distill-Any-Depth-Small | FP8 | 1.96x | 1.02x | 0.9999 | 0.0004 | 0.9962 |
| ZipDepth-Base | FP8 | 2.01x | 0.57x | 1.0000 | 0.0012 | 0.9928 |
| DA3-BASE | FP8 | 3.38x | 0.14x | 1.0000 | 0.0004 | 0.9873 |
| Depth-Anything-V2-Metric-Outdoor-Small | FP8 | 1.89x | 0.96x | 0.9999 | 0.0014 | 0.9553 |
| Distill-Any-Depth-Base | INT4 | 1.34x | 0.81x | 0.9999 | 0.0005 | 0.9937 |
| Depth-Anything-V2-Small | INT4 | 1.40x | 0.61x | 0.9893 | 0.0424 | 0.8622 |
| DA3-BASE | INT4 | 1.90x | 0.42x | 1.0000 | 0.0004 | 0.9881 |

No measured INT8 or NVFP4 row passed the strict production gate. MXFP4 remains
hidden because neither production runtime has a validated block-scale path.

No measured AMD RX 9060 XT (`gfx1200`, MIGraphX `0.1.2`) quantized row passed:
all tested quantized modes were slower than FP16, and one INT8 row also failed
the quality gate. The AMD production menu therefore exposes only `FP16` and
`FP32` until a future measurement passes both quality and speed.

## Deployment recommendations

- Prefer FP8 where the GUI exposes it; it is the strongest measured general
  quantized option on this NVIDIA profile.
- Treat INT4 as model-specific and experimental. It is exposed only for the
  measured model rows above.
- Do not expose INT8 for the currently measured models. Boundary fidelity and
  occasionally Spearman quality were insufficient even when throughput passed.
- Keep NVFP4 Blackwell-only and experimental. It must remain hidden until a
  model-specific row passes quality and latency gates.
- Keep MXFP4 hidden until TensorRT and MIGraphX support and validation exist.
- Regenerate and re-fingerprint the profile after any model, backend,
  quantization implementation, runtime, driver, or depth-resolution change.

The source benchmark is partial: 24 of 63 NVIDIA models and 7 of 63 AMD models
were measured. Unmeasured models remain FP16-only in production by design.
