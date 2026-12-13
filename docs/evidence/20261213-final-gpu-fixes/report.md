# GPU precision and backend correctness report (2026-12-13)

## Test environment

- NVIDIA: RTX 5070 Ti, CUDA PyTorch, TensorRT native
- AMD: Radeon RX 9060 XT (`gfx1200`), PyTorch `2.11.0+rocm10.1.0a20260822`, HIP `7.16.26332`, MIGraphX
- Depth long edge: 518 for the new runs; upstream-aligned inputs shown below
- Contract: accelerated, compiled, and GPU eager paths must use identical input/output shapes, remain on the GPU, contain no NaN/Inf, contain no zero-valued depth, and match within the parity gate

## Validated results

| Platform | Model | Input | Output | Accelerated runtime | Accel mean/P95 ms | Accel FPS | Eager FPS | Compile FPS | Accel vs eager mean/max/cosine | Accel vs compile mean/max/cosine | Valid |
|---|---|---:|---:|---|---:|---:|---:|---:|---|---|---|
| NVIDIA | MoGe3-L | 294x518 | 294x518 | TensorRT FP32-safe | 791.10/794.39 | 1.26 | 8.96 | 4.01 | 0.000090/0.001130/0.99999976 | 0.000120/0.001766/0.99999964 | yes |
| AMD | MoGe3-L | 294x518 | 294x518 | MIGraphX FP16 | 270.83/324.69 | 3.69 | 1.10 | 1.30 | 0.000538/0.005746/0.99999452 | 0.000666/0.005949/0.99999303 | yes |
| AMD | InfiniDepth-Large | 288x512 | 294x518 | MIGraphX FP16 | 46.32/46.84 | 21.59 | 6.88 | 20.04 | 0.000338/0.003698/0.99999863 | 0.000368/0.003708/0.99999839 | yes |
| AMD | FlashDepth-S | 294x518 | 294x518 | MIGraphX FP16 | 5.84/6.20 | 171.36 | 97.77 | 100.39 | 0.000126/0.002585/0.99999958 | 0.000122/0.002740/0.99999976 | yes |

All rows above report `finite=true`, `nonfinite_count=0`, and `zero_count=0`. The existing all-model comparison remains in `../20261213-official-backend-final/report.md`; the FlashDepth AMD compile correction is documented in `../20261213-flashdepth-amd-compile-fix/report.md`.

## Root causes fixed in this change

1. MoGe checkpoint loading omitted the DINOv2 `models` package. The required package and compile-safe `repeat`/buffer handling are restored.
2. MoGe inference parameters are frozen to buffers before `torch.compile`; this removes the PyTorch 2.11 AOTAutograd weakref failure while retaining the normal GPU eager parity gate.
3. Stabilized TensorRT ONNX names contain both `fp16` and `attnpfp32`-style suffixes. Precision detection now recognizes standalone tokens, so an FP16 TensorRT engine receives FP16 preprocessing instead of accidentally receiving FP32 preprocessing.
4. Sensitive attention stabilization now targets QK score MatMul and Softmax layers only, avoiding the hours-long engine builds caused by forcing every MatMul.
5. If FP16 TensorRT still produces invalid raw depth, the provider rebuilds a cached GPU FP32/TF32 engine and retries. The fallback is reported as `tensorrt-native-fp32-safe` with `executed_precision=fp32`; CPU fallback is never used.
6. AMD attention stabilization is enabled for DepthPro2, InfiniDepth, and MoGe families; FlashDepth ROCm compile keeps `max-autotune-no-cudagraphs`.
7. The GUI precision selector is populated from detected GPU/backend/model capabilities and remains a separate left-aligned row above Acceleration.

## Depth maps

### MoGe3-L on NVIDIA

![MoGe3-L NVIDIA accelerated](../20261213-final-moge/visuals/MoGe3-L-accelerated.png)

![MoGe3-L NVIDIA eager](../20261213-final-moge/visuals/MoGe3-L-upstream-eager.png)

### MoGe3-L on AMD

![MoGe3-L AMD accelerated](../20261213-final-moge-amd/visuals/MoGe3-L-accelerated.png)

![MoGe3-L AMD compile](../20261213-final-moge-amd/visuals/MoGe3-L-torch-compile.png)

### InfiniDepth-Large on AMD

![InfiniDepth-Large AMD accelerated](../20261213-final-infinidepth-large-amd/visuals/InfiniDepth-Large-accelerated.png)

![InfiniDepth-Large AMD eager](../20261213-final-infinidepth-large-amd/visuals/InfiniDepth-Large-upstream-eager.png)

## Notes and remaining blockers

- NVIDIA InfiniDepth-Small weights were not present in the local cache during this run, so that row could not be rerun.
- The NVIDIA InfiniDepth-Large TensorRT build is extremely slow on this host; the AMD MIGraphX/eager/compile paths were completed and validated. The NVIDIA build remains a draft-PR limitation rather than being reported as a pass.
- The production paths reject CPU tensors and never append a CPU fallback candidate. PNG export performs the expected host transfer only after inference; that transfer is not part of the model path.
- Generated model engines, calibration files, Inductor caches, and temporary benchmark artifacts are excluded from commits and are removed after validation.
