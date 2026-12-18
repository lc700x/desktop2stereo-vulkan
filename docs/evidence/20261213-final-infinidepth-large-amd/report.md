# FP16 three-way depth backend comparison: amd

Requested long edge: `518` (`294x518` source).
Each model is evaluated at its upstream-aligned input shape. TensorRT/MIGraphX, torch.compile, and upstream eager PyTorch all consume the same preprocessed tensor and produce a depth map at the same output resolution.

| Model | Family | Input | Output | TRT/MIGraphX FPS | Eager FPS | Compile FPS | Accel/Eager | Accel/Compile | Accel vs Eager mean/max/cos | Accel vs Compile mean/max/cos | Valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| InfiniDepth-Large | infinidepth | 288x512 | 294x518 | 21.59 | 6.88 | 20.04 | 3.14x | 1.08x | 0.000338/0.003698/0.99999863 | 0.000368/0.003708/0.99999839 | yes |

## Validation contract

- `Input` is the upstream-aligned tensor shape after the shared bicubic preprocessor.
- `Output` is the depth-map shape after the shared linear DIBR postprocessor.
- `Valid=yes` requires shape equality for every available path, GPU-only execution, and finite, nonzero depth on each path.
- Timing includes preprocessing, model execution, synchronization, and DIBR postprocessing.
- The original column is eager upstream PyTorch FP16, never TensorRT or MIGraphX.

## Files

- `results.json`: full provider metadata, per-path timing, shapes, errors, and comparisons
- `visuals/`: accelerated, upstream-eager, and torch.compile depth maps
