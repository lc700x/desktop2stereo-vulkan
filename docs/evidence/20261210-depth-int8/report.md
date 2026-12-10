# INT8 Depth Quantization Report

FP32 and INT8 depth inference were compared at requested 16:9 long edges 512 and 508.
Actual patch-aligned input sizes may differ and are recorded per row.

- Evaluated pairs: 2
- Accepted INT8 results: 1
- Acceptance gate: any FPS improvement, Spearman >= 0.90, normalized MAE <= 0.10, no NaN/Inf/zero depth.

| Platform | Model | Long edge | Actual input | FP32 FPS | INT8 FPS | Spearman | NMAE | Valid | Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| nvidia | FlashDepth-S | 512 | [294, 518] | 50.59 | 64.32 | 0.9833 | 0.0101 | True | True |
| amd | FlashDepth-S | 512 | [294, 518] | 120.84 | 126.31 | 0.3598 | 0.2395 | True | False |
