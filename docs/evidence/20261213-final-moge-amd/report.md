# FP16 three-way depth backend comparison: amd

Requested long edge: `518` (`294x518` source).
Each model is evaluated at its upstream-aligned input shape. TensorRT/MIGraphX, torch.compile, and upstream eager PyTorch all consume the same preprocessed tensor and produce a depth map at the same output resolution.

| Model | Family | Input | Output | TRT/MIGraphX FPS | Eager FPS | Compile FPS | Accel/Eager | Accel/Compile | Accel vs Eager mean/max/cos | Accel vs Compile mean/max/cos | Valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| MoGe3-L | moge-3 | 294x518 | 294x518 | 3.69 | 1.10 | 1.30 | 3.36x | 2.85x | 0.000538/0.005746/0.99999452 | 0.000666/0.005949/0.99999303 | yes |

## Validation contract

- `Input` is the upstream-aligned tensor shape after the shared bicubic preprocessor.
- `Output` is the depth-map shape after the shared linear DIBR postprocessor.
- `Valid=yes` requires shape equality for every available path, GPU-only execution, and finite, nonzero depth on each path.
- Timing includes preprocessing, model execution, synchronization, and DIBR postprocessing.
- The original column is eager upstream PyTorch FP16, never TensorRT or MIGraphX.

## Files

- `results.json`: full provider metadata, per-path timing, shapes, errors, and comparisons
- `visuals/`: accelerated, upstream-eager, and torch.compile depth maps
