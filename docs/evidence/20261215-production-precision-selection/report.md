# Production GPU Precision Selection

This report records the production allow-list derived from the measured precision matrix in
[`docs/evidence/20261213-bl-focus-validation/report.md`](../20261213-bl-focus-validation/report.md).
No inference fallback to CPU is allowed. FP16 remains the production default, and FP32 remains
available as the compatibility/reference baseline.

## Production Gate

A quantized mode is exposed in production only when its measured row proves all of the following:

- Finite depth output with zero NaN/Inf samples and zero-valued depth samples.
- Requested precision was actually executed by the GPU accelerator.
- GPU-only inference, with no CPU fallback.
- Spearman correlation at least `0.98` against the FP32 reference.
- Normalized MAE at most `0.05`, which is reported in the GUI as at least `95.00%` accuracy.
- Boundary F1 at least `0.85`.
- High-frequency detail-noise ratio at most `0.25` for FP8 and `0.35` for INT8/NVFP4/INT4.
- Throughput at least `1.10x` the FP16 baseline and P95 latency at most `1.05x` FP16.

The runtime profile is keyed by vendor, GPU architecture, device name, PyTorch/CUDA/HIP versions,
accelerator and version, model name, and depth resolution. Unmeasured or stale combinations fail
closed to FP16/FP32.

## Retained Quantized Modes

Only the following two combinations pass every production gate:

| Platform | GPU | Accelerator | Model | Resolution | Mode | FP16 FPS | Mode FPS | FPS Ratio | FP16 P95 ms | Mode P95 ms | Accuracy | Spearman | NMAE | Boundary F1 | Noise Ratio |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA | RTX 5070 Ti | TensorRT 10.14 | `depth-anything-large` | 518 | FP8 | 106.22 | 128.67 | 1.21x | 10.20 | 8.53 | 97.92% | 0.9890 | 0.0208 | 0.9619 | 0.0545 |
| NVIDIA | RTX 5070 Ti | TensorRT 10.14 | `Metric-Video-Depth-Anything-Large` | 518 | FP8 | 775.50 | 877.35 | 1.13x | 1.40 | 1.35 | 97.99% | 0.9946 | 0.0201 | 0.8743 | 0.1132 |

Both rows are GPU-only, contain zero NaN/Inf samples and zero zero-valued depth samples, and keep
the requested precision label. These are the only quantized entries shipped in
`src/desktop2stereo/stereo_runtime/gpu_precision_validation.json`.

### Depth Evidence

Depth-Anything-Large at 518: the FP8 tile passes and is retained; the noisy INT8 tile and the
remaining lower/experimental modes are not exposed in production.

![Depth-Anything-Large FP32/FP16/INT8/FP8/NVFP4/INT4 comparison](../20261213-bl-focus-validation/visuals/nvidia/depth-anything-large/518/contact.jpg)

Metric-Video-Depth-Anything-Large at 518: only FP8 meets the quality and speed gates.

![Metric-Video-Depth-Anything-Large depth comparison](../20261213-bl-focus-validation/visuals/nvidia/Metric-Video-Depth-Anything-Large/518/contact.jpg)

## Removed or Hidden Production Modes

- **NVIDIA INT8/INT4/NVFP4:** every measured row for all catalog models either failed depth quality,
  was slower than the FP16 production gain requirement, or did not complete with a GPU-only
  precision proof. They are not exposed as selectable GUI options.
- **AMD MIGraphX quantized modes:** every RX 9060 XT (`gfx1200`) quantized row was either slower than
  FP16, missed the `1.10x` FPS / `1.05x` P95 gate, failed depth quality, or failed to execute. The
  AMD section of the production profile is intentionally empty, leaving FP16/FP32 only.
- **MXFP4:** intentionally skipped and absent from production for both NVIDIA and AMD.
- **Other GPUs and resolutions:** no untested RTX 2000-5000 or RX 6000-9000 combination is promoted
  automatically. Each combination must pass the same measured gate on its own hardware before a
  quantized option can appear.

## Implementation

- `precision_validation.py` enforces the quality, validity, noise, speed, and latency gates and no
  longer marks failed/slower modes as "Experimental" selectable options.
- `gpu_capabilities.py`, the GUI handler, and the runtime fallback ladder expose only
  `cap.available == True` modes; there is no developer/experimental escape hatch in production.
- `bench_depth_precision_matrix.py` writes only gate-approved quantized modes into the bundled
  runtime profile while preserving raw failing rows in the evidence report.
- The Precision dropdown is therefore capability-driven: it shows `FP8` for the two retained
  NVIDIA combinations and only `FP16`/`FP32` everywhere else.

## Local Hardware Capability Probe

The production capability probe was run against the local CUDA and ROCm environments after the
profile was filtered:

- `NVIDIA GeForce RTX 5070 Ti` (`sm_120`, TensorRT): across the catalog, only
  `depth-anything-large` and `Metric-Video-Depth-Anything-Large` expose `FP8` in addition to
  `FP16`/`FP32`.
- `AMD Radeon RX 9060 XT` (`gfx1200`, MIGraphX): across the catalog, every model exposes only
  `FP16`/`FP32`.
- No available precision requires or permits CPU inference.
