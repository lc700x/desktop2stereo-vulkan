# FP16 TensorRT/MIGraphX vs torch.compile vs upstream PyTorch

All successful rows satisfy the same contract: upstream-aligned input shape, identical output depth shape, CUDA/ROCm execution only, no CPU fallback, finite values, no zero-valued depth, and non-constant dynamic range.

## AMD

Valid models: `11/13`

| Model | Family | Input | Output | Accel FPS | Eager FPS | Compile FPS | Accel ms/p95 | Accel vs Eager mean/max/cos | Accel vs Compile mean/max/cos | Valid |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| DA3-BASE | da3 | 294x518 | 294x518 | 79.96 | 19.56 | 37.95 | 12.506/12.722 | 0.000237/0.002725/0.99999911 | 0.000208/0.002763/0.99999917 | yes |
| DA3METRIC-LARGE | da3 | 294x518 | 294x518 | 30.25 | 15.11 | 23.47 | 33.052/33.819 | 0.000273/0.227653/0.99998838 | 0.000431/0.227586/0.99998599 | yes |
| DA3MONO-LARGE | da3 | 294x518 | 294x518 | 28.23 | 14.65 | 22.16 | 35.425/35.552 | 0.000269/0.102532/0.99999768 | 0.000232/0.029209/0.99999887 | yes |
| Depth-Anything-V2-Small | depth-anything-v2 | 294x518 | 294x518 | 202.88 | 62.60 | 78.37 | 4.929/5.002 | 0.000699/0.009170/0.99999738 | 0.000474/0.007938/0.99999809 | yes |
| DepthPro2-S | depth-pro-2 | 288x512 | 294x518 | 160.23 | 74.66 | - | 6.241/6.284 | 0.000099/0.000923/0.99999988 | shape mismatch | no |
| Distill-Any-Depth-Base | distill-any-depth | 294x518 | 294x518 | 95.25 | 34.60 | 43.02 | 10.498/10.638 | 0.000178/0.022658/0.99999934 | 0.000251/0.020913/0.99999923 | yes |
| FlashDepth-S | flashdepth | 294x518 | 294x518 | 164.96 | 88.71 | 132.03 | 6.062/6.194 | 0.000126/0.002585/0.99999958 | 0.323938/0.936785/0.65197968 | no |
| Metric-Video-Depth-Anything-Base | metric-video-depth-anything | 294x518 | 294x518 | 77.49 | 31.27 | 35.31 | 12.906/13.439 | 0.016982/0.134458/0.99735677 | 0.016705/0.134640/0.99741918 | yes |
| Metric-Video-Depth-Anything-Large | metric-video-depth-anything | 294x518 | 294x518 | 25.00 | 19.30 | 19.56 | 39.999/41.433 | 0.019388/0.206375/0.99723905 | 0.019235/0.207092/0.99725550 | yes |
| Video-Depth-Anything-Base | video-depth-anything | 294x518 | 294x518 | 77.32 | 35.26 | 36.44 | 12.934/13.352 | 0.000283/0.068042/0.99999619 | 0.000273/0.031529/0.99999803 | yes |
| Video-Depth-Anything-Large | video-depth-anything | 294x518 | 294x518 | 26.81 | 19.55 | 20.21 | 37.306/37.368 | 0.014278/0.057137/0.99802029 | 0.014145/0.056663/0.99804544 | yes |
| ZipDepth-Base | zipdepth | 512x928 | 294x518 | 208.52 | 158.66 | 157.98 | 4.796/4.817 | 0.000236/0.003931/0.99999875 | 0.000220/0.004274/0.99999881 | yes |
| depth-anything-base | depth-anything-v1 | 294x518 | 294x518 | 90.39 | 32.15 | 44.34 | 11.063/11.124 | 0.000149/0.006084/0.99999928 | 0.000134/0.005368/0.99999940 | yes |

### Blocked rows

- `DepthPro2-S`: torch.compile: InductorError: RuntimeError: Compiler: cl is not found.

Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo"

- `FlashDepth-S`: validity gate rejected finite/zero/constant or shape mismatch

## NVIDIA

Valid models: `13/15`

| Model | Family | Input | Output | Accel FPS | Eager FPS | Compile FPS | Accel ms/p95 | Accel vs Eager mean/max/cos | Accel vs Compile mean/max/cos | Valid |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| DA3-BASE | da3 | 294x518 | 294x518 | 261.24 | 42.30 | 105.74 | 3.828/3.930 | 0.000262/0.003743/0.99999809 | 0.000457/0.004063/0.99999803 | yes |
| DA3METRIC-LARGE | da3 | 294x518 | 294x518 | 126.59 | 41.19 | 60.78 | 7.899/8.155 | 0.017316/0.154129/0.99731272 | 0.017039/0.154119/0.99735075 | yes |
| DA3MONO-LARGE | da3 | 294x518 | 294x518 | 117.65 | 18.43 | 17.07 | 8.500/8.509 | 0.009114/0.043690/0.99907857 | 0.009144/0.027236/0.99907720 | yes |
| Depth-Anything-V2-Small | depth-anything-v2 | 294x518 | 294x518 | 424.26 | 129.62 | 208.91 | 2.357/2.445 | 0.000356/0.011545/0.99999899 | 0.000311/0.011641/0.99999911 | yes |
| DepthPro2-S | depth-pro-2 | 288x512 | 294x518 | 412.04 | 24.54 | 189.89 | 2.427/2.807 | 0.003624/0.015188/0.99982280 | 0.003635/0.015243/0.99981987 | yes |
| Distill-Any-Depth-Base | distill-any-depth | 294x518 | 294x518 | 274.97 | 25.53 | 193.09 | 3.637/3.703 | 0.000208/0.015630/0.99999887 | 0.000217/0.015604/0.99999887 | yes |
| FlashDepth-S | flashdepth | 294x518 | 294x518 | 431.42 | 46.78 | 222.82 | 2.318/2.394 | 0.000128/0.002968/0.99999928 | 0.000167/0.003015/0.99999917 | yes |
| InfiniDepth-Small | infinidepth | 288x512 | 294x518 | - | 39.99 | 100.61 | - | shape mismatch | shape mismatch | no |
| Metric-Video-Depth-Anything-Base | metric-video-depth-anything | 294x518 | 294x518 | 91.42 | 85.25 | 156.78 | 10.938/14.222 | 0.000554/0.018145/0.99999517 | 0.000437/0.016673/0.99999547 | yes |
| Metric-Video-Depth-Anything-Large | metric-video-depth-anything | 294x518 | 294x518 | 107.82 | 44.73 | 66.46 | 9.275/9.326 | 0.000511/0.017286/0.99999321 | 0.000511/0.016178/0.99999321 | yes |
| MoGe3-L | moge-3 | 294x518 | 294x518 | - | - | - | - | shape mismatch | shape mismatch | no |
| Video-Depth-Anything-Base | video-depth-anything | 294x518 | 294x518 | 229.86 | 81.09 | 158.21 | 4.350/4.666 | 0.000430/0.048335/0.99999750 | 0.000401/0.054882/0.99999619 | yes |
| Video-Depth-Anything-Large | video-depth-anything | 294x518 | 294x518 | 107.42 | 46.66 | 59.15 | 9.309/9.896 | 0.000207/0.010230/0.99999899 | 0.000218/0.014302/0.99999875 | yes |
| ZipDepth-Base | zipdepth | 512x928 | 294x518 | 425.05 | 277.84 | 322.09 | 2.353/2.457 | 0.000209/0.004250/0.99999923 | 0.000210/0.002861/0.99999923 | yes |
| depth-anything-base | depth-anything-v1 | 294x518 | 294x518 | 59.62 | 94.55 | 191.75 | 16.774/18.534 | 0.000220/0.007095/0.99999899 | 0.000231/0.007095/0.99999887 | yes |

### Blocked rows

- `InfiniDepth-Small`: accelerated: RuntimeError: TensorRT produced invalid depth output for InfiniDepth-Small: non-finite values (147456/147456)
- `MoGe3-L`: accelerated: RuntimeError: TensorRT produced invalid depth output for MoGe3-L: non-finite values (152292/152292); upstream eager: ModuleNotFoundError: No module named 'stereo_runtime.model_impl.moge.model.modules.dinov2.models'; torch.compile: ModuleNotFoundError: No module named 'stereo_runtime.model_impl.moge.model.modules.dinov2.models'

## Depth maps

The contact sheet compares accelerated depth on the left with upstream eager depth on the right for representative NVIDIA and AMD models. All tiles use the same linear DIBR response and the same output resolution.

![Accelerated vs upstream eager depth maps](visuals/contact-sheet.png)

## Runtime corrections verified by this run

- Video-Depth-Anything and Metric-Video-Depth-Anything graphs now export the official single-frame temporal head instead of the noisy base-DPT shortcut. Corrected artifacts use the `temporal_` cache contract.
- TensorRT plans are device-specific and source-specific: incompatible plans and plans older than their ONNX source are rebuilt automatically.
- FP16 engines are built from FP16 ONNX graphs, never from an FP32 ONNX shortcut.
- `torch.compile` is accepted only when its canonical depth agrees with GPU eager output (`cosine >= 0.99`, mean absolute difference `<= 0.05`); otherwise the provider stays on GPU eager or MIGraphX.
- ONNX Runtime paths no longer register `CPUExecutionProvider`; NVIDIA TENSORRT-EP and CUDA-EP remain GPU-only.
- Shared depth postprocessing rejects all-nonfinite, all-zero, and constant official outputs, and sanitizes partial nonfinite samples before DIBR.

## Interpretation

- `Input` is the upstream-aligned tensor shape after the shared bicubic preprocessor.
- `Output` is the DIBR depth-map shape; all reported rows must agree across TRT/MIGraphX, eager, and compiled paths.
- Timing includes preprocessing, synchronized model execution, and DIBR postprocessing.
- `Accel vs Eager` and `Accel vs Compile` are `mean_abs_diff/max_abs_diff/cosine`.
- The upstream-eager path uses the bundled official model code in eager FP16 mode; it is never TensorRT or MIGraphX.

## Files

- `results.json`: merged full timing, provider metadata, shape, finite/zero statistics, errors, and comparisons
- `results.csv`: compact per-model summary
