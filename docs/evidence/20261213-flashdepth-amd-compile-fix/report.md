# FlashDepth-S AMD torch.compile correction

## Result

The corrupted FlashDepth-S AMD `torch.compile` image is fixed for the accelerated production path.

- GPU: AMD Radeon RX 9060 XT (`gfx1200`)
- Runtime: PyTorch `2.11.0+rocm10.1.0a20260822`, HIP `7.16.26332`
- Resolution: `294x518` model input, `294x518` depth output (`518` long edge)
- Precision: FP16
- Inference device: ROCm GPU only

![Before and after](visuals/contact-sheet.png)

## Root cause and fix

The default ROCm Inductor CUDA-graph path returned finite, nonzero depth with severe vertical stripe corruption. The model graph, input mapping, MIGraphX engine, and GPU eager path were correct.

The FlashDepth ROCm compile path now uses:

```python
mode="max-autotune-no-cudagraphs"
```

The existing GPU eager-versus-compiled parity gate remains active. If compile fails, produces invalid depth, or differs from GPU eager beyond `cosine >= 0.99` and `mean_abs_diff <= 0.05`, production falls back to GPU eager, never CPU.

A `GpuOnlyProvider` production-path check confirmed:

- `compile_active=true`
- `compile_validated=true`
- `fallback_reason=null`
- `gpu_only=true`
- output device `cuda:0`
- finite values, zero zeros, and non-constant depth

The saved production depth map differs from the fixed compile, GPU eager, and MIGraphX maps by only `0.000144`, `0.000082`, and `0.000135` mean absolute image error respectively.

## 518-resolution performance

| Path | Mean ms | P95 ms | FPS | Valid | Difference vs GPU eager (mean/max/cosine) |
|---|---:|---:|---:|---|---|
| MIGraphX FP16 | 5.836 | 6.197 | 171.36 | yes | 0.000126/0.002585/0.99999958 |
| Fixed ROCm `torch.compile` | 9.961 | 10.569 | 100.39 | yes | 0.000122/0.002740/0.99999976 |
| GPU eager FP16 | 10.228 | 10.728 | 97.77 | yes | reference |
| Previous default AMD `torch.compile` | 7.574 | 7.621 | 132.03 | **no** | 0.323986/0.936785/0.651801 |

The default compile result was faster but invalid. The corrected compile path is faster than GPU eager while producing the expected depth structure. MIGraphX remains the fastest AMD backend for this model.

## Resolution and numeric contract

- Accelerated, compiled, and eager outputs all have shape `[1, 1, 294, 518]`.
- Every reported output is finite.
- Every reported output has `zero_count=0`.
- Every reported output is non-constant.
- The production wrapper rejects CPU tensors and records a fallback reason if compilation is not accepted.

## Files

- `results.json`: 518-resolution three-way benchmark, including 20 timed iterations per path
- `results.csv`: compact benchmark summary
- `before-default-compile.json`: prior corrupted default compile metrics
- `production-verify.json`: production `GpuOnlyProvider` compile validation
- `visuals/contact-sheet.png`: before, fixed compile, GPU eager, and MIGraphX depth maps
