# Adaptive GPU Precision Matrix

This branch adds architecture-aware precision selection and a reproducible all-model
benchmark matrix for Desktop2Stereo depth inference.

## Capability rules

| GPU family | Baseline modes | Quantized modes |
|---|---|---|
| RTX 20 Turing | FP32, FP16 | INT8 |
| RTX 30 Ampere | FP32, FP16 | INT8 |
| RTX 40 Ada | FP32, FP16 | INT8, FP8 |
| RTX 50 Blackwell | FP32, FP16 | INT8, FP8, NVFP4 |
| RX 6000 RDNA 2 | FP32, FP16 | INT8 |
| RX 7000 RDNA 3 | FP32, FP16 | INT8 |
| RX 9000 RDNA 4 | FP32, FP16 | INT8, FP8 |

Precision entries are exposed only when the GPU architecture, backend package, model
artifact, and runtime probe all support them. FP4-family modes are native-backend-only.

## Runtime policy

- The Precision menu is rebuilt when the compute device, accelerator, or model changes.
- Modes are presented in expected speed order: `INT4`, `NVFP4`, `INT8`, `FP8`, `FP16`,
  then `FP32`. The measured benchmark report is authoritative when a runtime does
  not achieve that order.
- FP16 is the default and is the preferred fallback; FP32 is retained only as a diagnostic
  mode and is never selected implicitly for GPU inference.
- Unsupported modes are hidden, and an unsupported saved mode falls back to GPU FP16.
- Measured model/GPU profiles are bundled with the runtime; a quantized mode is exposed only after
  passing finite/zero/quality gates and measuring faster than its FP16 baseline.
- Depth preprocessing, inference, and postprocessing must execute on the selected GPU.
- Host CPU is allowed only for export, calibration, evidence handling, and UI work.
- A CPU output tensor or implicit CPU provider is treated as a validation failure.

## Benchmark contract

- Every registered model is benchmarked on the local RTX 5070 Ti and RX 9060 XT.
- Models use their native 518 or 512 depth resolution, with actual patch-aligned sizes reported.
- FP16 is the performance and numerical baseline.
- The speed-validity gate requires measured `INT4 > INT8 > FP8 > FP16` for models where all
  four modes are exposed. Mixed-precision graphs are allowed, but host CPU inference and
  FP32 substitution are not accepted as accelerated results.
- Non-quantized layers use a stepped fallback only after the pure target graph is invalid:
  INT4 first tries INT8, then FP8, then FP16; INT8 first tries FP8, then FP16. A valid pure
  INT8/INT4 graph is preferred even when it is slower than FP16; measured speed gates only
  control what the UI exposes.
- NVIDIA FP8 uses explicit ModelOpt Q/DQ nodes before the TensorRT FP8 build. The builder
  flag alone is not treated as FP8 quantization.
- TensorRT uses FP16 as the fallback for INT8/INT4/FP4 weak-typed networks. Blackwell rejects
  INT8+FP8 mixed precision unless the network is strongly typed, so FP8 remains a separate
  target-precision build rather than being silently mixed into a different requested mode.
- AMD parses the validated QLinear/QDQ/FP4 graph first and applies a program-level FP8
  autocast when available. A full-graph FP16 pass is used only when FP8 is unavailable because
  it can collapse transformer depth outputs to a constant; FP8 compilation failure also retries
  the validated graph with FP16.
- NVIDIA's FP4 target is NVFP4. MXFP4 experiments are skipped on both NVIDIA and AMD because
  there is no validated compatible execution path; the runtime does not relabel NVFP4 results
  as MXFP4.
- Reports include depth maps, FPS, latency percentiles, peak VRAM, artifact size, GPU-only
  status, finite/zero sample counts, and fidelity metrics.
- Runs are resumable and record failures without silently claiming unsupported precision.

## AMD fallback validation

On 2026-12-12, `Distill-Any-Depth-Small` at input size `294x518` was validated on an AMD
Radeon RX 9060 XT (`gfx1200`, RDNA 4):

| Mode | FPS | Mean latency | NaN/Inf | Zeros | Quality gate |
|---|---:|---:|---:|---:|---|
| FP16 | 126.01 | 7.94 ms | 0 | 0 | baseline |
| INT8 + FP8 fallback | 129.24 | 7.74 ms | 0 | 0 | pass |

An isolated comparison showed that INT8 with FP8-only fallback produced a valid depth map,
while applying a full-graph FP16 pass afterward collapsed every sample to a constant. The
runtime therefore keeps FP8 fallback separate from FP16 and uses FP16 only when FP8 is
unavailable or fails to compile.
