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
- Unsupported modes are hidden, and an unsupported saved mode falls back to GPU FP16.
- Depth preprocessing, inference, and postprocessing must execute on the selected GPU.
- Host CPU is allowed only for export, calibration, evidence handling, and UI work.
- A CPU output tensor or implicit CPU provider is treated as a validation failure.

## Benchmark contract

- Every registered model is benchmarked on the local RTX 5070 Ti and RX 9060 XT.
- Models use their native 518 or 512 depth resolution, with actual patch-aligned sizes reported.
- FP16 is the performance and numerical baseline.
- Reports include depth maps, FPS, latency percentiles, peak VRAM, artifact size, GPU-only
  status, finite/zero sample counts, and fidelity metrics.
- Runs are resumable and record failures without silently claiming unsupported precision.
