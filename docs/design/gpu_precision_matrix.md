# Adaptive GPU Precision Matrix

This branch adds architecture-aware precision selection and a reproducible all-model
benchmark matrix for Desktop2Stereo depth inference.

## Capability rules

| GPU family | Baseline modes | Quantized modes |
|---|---|---|
| RTX 20 Turing | FP32, FP16 | INT8 |
| RTX 30 Ampere | FP32, FP16 | INT8 |
| RTX 40 Ada | FP32, FP16 | INT8, FP8 |
| RTX 50 Blackwell | FP32, FP16 | INT8, FP8, native FP4 modes after runtime probes |
| RX 6000 RDNA 2 | FP32, FP16 | INT8 |
| RX 7000 RDNA 3 | FP32, FP16 | INT8 |
| RX 9000 RDNA 4 | FP32, FP16 | INT8, FP8 |

Precision entries are exposed only when the GPU architecture, backend package, model
artifact, and runtime probe all support them. FP4-family modes are native-backend-only.

## Runtime policy

- The Precision menu is rebuilt when the compute device, accelerator, or model changes.
- Modes are presented in expected speed order: `INT4`, 4-bit FP formats, `INT8`, `FP8`,
  `FP16`, then `FP32`. The measured benchmark report is authoritative when a runtime does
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
- AMD low-bit builds lower non-quantized float nodes to FP16 at the ONNX level while preserving
  QLinear/QDQ operators; TensorRT uses FP16 as the fallback precision for non-quantized layers.
- Reports include depth maps, FPS, latency percentiles, peak VRAM, artifact size, GPU-only
  status, finite/zero sample counts, and fidelity metrics.
- Runs are resumable and record failures without silently claiming unsupported precision.
