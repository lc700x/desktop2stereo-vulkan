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
- Auto is the GUI default for NVIDIA TensorRT and AMD MIGraphX and resolves to the first
  available mode classified Recommended in speed order (FP8 when validated, otherwise FP16).
  FP16 remains the explicit default and is the preferred fallback; FP32 is retained only as
  a diagnostic mode and is never selected implicitly for GPU inference.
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
  INT4 first tries INT8, then FP8, then FP16; INT8 first tries FP8, then FP16. The runtime
  checks both the GPU architecture and the active TensorRT/MIGraphX capability before each
  step. If FP8 is unsupported by either layer, the ladder skips it and goes directly to FP16.
  A valid pure INT8/INT4 graph is preferred even when it is slower than FP16; measured speed
  gates only control what the UI exposes.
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
- The depth-map validity gate rejects non-finite or zero values and any quantized map whose
  high-frequency noise ratio exceeds its precision-specific budget against FP16: FP8 uses a
  stricter 0.25 limit because visible edge grain appears there first, while INT8, INT4, and
  NVFP4 use 0.35. Spearman, NMAE, RMSE, and Boundary F1 remain diagnostic metrics rather than
  automatic fallback triggers.
- Reports include depth maps, FPS, latency percentiles, peak VRAM, artifact size, GPU-only
  status, finite/zero sample counts, noise ratio, and fidelity metrics.
- Runs are resumable and record failures without silently claiming unsupported precision.

## Fusion and performance diagnosis

The `Distill-Any-Depth-Small` probe shows that quantization did **not** remove the
main TensorRT MHA/GEMM fusions. TensorRT retained 12 MHA fusions in every mode:
FP16 had 141 engine layers, FP8 153, INT8 213, INT4 189, and NVFP4 189. The INT8
regression therefore comes from additional Q/DQ, scale, and conversion kernels at
batch size 1, not from lost MHA fusion. Disabling MHA Q/DQ did not remove the
extra kernels and did not recover the frame rate.

For MIGraphX, the compiled program retained 164 code objects and 72 MLIR dot
operations in FP16 and INT8 (INT4 retained 162 code objects and 72 dot
operations). The difference is the quantization/conversion instruction count:
14 for FP16, 78 for INT8, 153 for FP8, and 24 for INT4. The quantized programs
are larger on disk and use more resident memory on RX 9060 XT, so there is no
memory-saving exception to expose a slower AMD mode.

Observed probe values (input `294x518`):

| Platform | Mode | Artifact | Fresh load VRAM | FPS | Diagnosis |
|---|---|---:|---:|---:|---|
| RTX 5070 Ti | FP16 | 51.0 MB | 180 MB | baseline | reference |
| RTX 5070 Ti | FP8 | 27.6 MB | 90 MB | +13% | explicit Q/DQ, fusion retained |
| RTX 5070 Ti | INT4 | 21.0 MB | 148 MB | +35% | smaller engine, fusion retained |
| RTX 5070 Ti | NVFP4 | 25.9 MB | 148 MB | +14% | native Blackwell FP4 |
| RTX 5070 Ti | INT8 | 38.6 MB | 178 MB | slower | 213 layers; Q/DQ/scale overhead |
| RX 9060 XT | FP16 | 113.1 MB | 238 MB | baseline | reference |
| RX 9060 XT | INT8 | 169.1 MB | 345 MB | +1% | slightly faster, no memory saving |
| RX 9060 XT | FP8 | 156.9 MB | 305 MB | slower | 153 conversion instructions |
| RX 9060 XT | INT4 | 179.6 MB | 327 MB | slower | storage/dequant overhead |

The report remains fail-closed: a valid but slower mode may be retained in the
raw matrix for diagnosis, but it is not exposed by the measured UI capability
gate. NVFP4 and INT4 are the preferred NVIDIA low-bit modes when their measured
speed and quality gates pass.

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
