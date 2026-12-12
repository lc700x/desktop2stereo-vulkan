# FlashDepth-S TensorRT INT8 Depth Fix

## Symptom

The previous NVIDIA FlashDepth-S INT8 depth maps passed the finite/zero checks but
showed large structured blocks, holes, and edge corruption. The old benchmark
result was:

- Spearman: `0.8973`
- normalized MAE: `0.1933`
- boundary F1: `0.3644`
- Result: `quality_failed`

This was not a NaN/Inf or zero-depth failure. It was accumulated quantization
error in the DPT depth decoder.

## Root cause

FlashDepth's ONNX graph contains 31 convolution nodes. The earlier TensorRT INT8
selection only protected DA3 refiners and returned `None` for FlashDepth, so ONNX
Runtime Q/DQ quantization selected every Conv unless the model was hidden by the
validation gate. That included:

- `/depth_head/projects.*`
- `/depth_head/resize_layers.*`
- every `/depth_head/refinenet*`
- `/output_conv1` and `/output_conv2`

Those low-amplitude decoder features are sensitive to activation quantization.
Small errors in the projection and pyramid path are amplified by the refinenet
and output convolutions, producing the block texture visible in the old report.

## Fix

FlashDepth now has an explicit, graph-level INT8 scope in
`_tensorrt_int8_nodes()`:

- quantize only the backbone `/patch_embed/` convolution
- keep the complete `/depth_head/` decoder in floating point
- keep output convolutions in floating point
- expose TensorRT INT8 again only because the corrected scope passes validation

This is a build-graph fix, not a runtime fallback. Non-INT8 layers remain on the
TensorRT FP16 path configured by the INT8 builder.

## Validation

Hardware and runtime:

- NVIDIA GeForce RTX 5070 Ti, SM120
- TensorRT `10.14.1.48.post1`
- depth resolution: `518 x 294`
- three deterministic held-out samples
- 10 warmup iterations, 50 measured iterations

| Mode | FPS | Mean latency | Spearman min | NMAE max | Boundary F1 min | NaN/Inf | Zeros |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 1702.95 | 0.587 ms | baseline | baseline | baseline | 0 | 0 |
| INT8 scoped | 2062.80 | 0.485 ms | 0.9698 | 0.0128 | 0.9271 | 0 | 0 |

Both modes stayed on the GPU. The generated evidence contains the FP16 depth map,
INT8 depth map, and their diff under `visuals/nvidia/FlashDepth-S/518/`.
