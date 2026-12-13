# FP16 深度图异常根因与修复报告

日期：2026-12-13  
输入：`samples/house.jpg`，深度长边 518（实际网络输入 294x518）  
硬件：NVIDIA RTX 5070 Ti / AMD RX 9060 XT  
精度：FP16；TensorRT / MIGraphX；不允许 CPU fallback

## 结论

`DA3MONO-LARGE`、`DA3-SMALL` 和 `FlashDepth-S` 的低对比度/噪声并非 FP16 推理误差。原始输出对比显示 TensorRT、MIGraphX 与 ONNX Runtime 的 FP16 结果高度一致：

| Model | Reference -> Runtime | Max abs diff | Mean abs diff | Cosine | GPU |
|---|---|---:|---:|---:|---|
| FlashDepth-S | ONNX CUDA -> TensorRT | 0.01709 | 0.001028 | 0.99999893 | RTX 5070 Ti |
| FlashDepth-S | PyTorch ROCm -> MIGraphX | 0.03467 | 0.003529 | 0.99999928 | RX 9060 XT |
| DA3-SMALL | ONNX CUDA -> TensorRT | 0.01660 | 0.000614 | 0.99999940 | RTX 5070 Ti |
| DA3-SMALL | ONNX CPU -> MIGraphX | 0.01074 | 0.000776 | 0.99999952 | RX 9060 XT |
| DA3MONO-LARGE | ONNX CUDA -> TensorRT | 0.02734 | 0.001194 | 0.99999923 | RTX 5070 Ti |
| DA3MONO-LARGE | ONNX CPU -> MIGraphX | 0.03906 | 0.001209 | 0.99999928 | RX 9060 XT |

真正原因是深度语义和显示动态范围：

- DA3 系列输出 `relative_z_depth`。转换为 `1/z` 后，天空形成大面积远平面平台，现有线性 2%/98% 归一化把建筑主体压到暗端，所以 `DA3MONO-LARGE` 看起来几乎全黑，`DA3-SMALL` 对比度也偏低。
- FlashDepth 输出 `relative_inverse_depth`，原始预测约 48.5% 精确为 0（合法远平面），近处响应长尾明显；线性预览会压低中间层。开启兼容路径后，单帧高纹理也会被放大成视觉噪声。
- FlashDepth 生产预处理原来使用 bilinear；官方训练/评估链路使用 cubic。现已改为 antialiased bicubic，并保持 ImageNet normalization。
- 物理 DIBR response 没有被 gamma 修改；gamma 仅用于 GUI debug preview 和证据 PNG。混叠抑制在 model grid 上以 strength 2.0 执行。

## 修复

1. 新增 display-only response gamma：DA3 Z-depth 为 `0.4`，FlashDepth 为 `0.35`。
2. Vulkan debug preview 和 benchmark PNG 使用该显示曲线；真实 disparity/warp 仍使用线性 response。
3. FlashDepth 的 PyTorch、ONNX、TensorRT、MIGraphX 共享预处理器改为 antialiased bicubic。
4. benchmark 默认应用 model-grid depth antialiasing `2.0`，并在结果中记录 `depth_antialias_strength` 和 `display_gamma`。
5. 所有最终 depth tensor 均通过 finite/zero gate；最终输出无 NaN、Inf、Zero，TensorRT/MIGraphX 路径均为 GPU-only。

## FP16 性能

| GPU | Model | Precision | FPS | Mean ms | P95 ms | Peak VRAM MB | Finite / NaN / Zero | GPU-only |
|---|---|---:|---:|---:|---:|---:|---|---|
| RTX 5070 Ti | DA3-SMALL | FP16 | 304.68 | 3.282 | 3.876 | 192.0 | yes / 0 / 0 | yes |
| RTX 5070 Ti | DA3MONO-LARGE | FP16 | 123.14 | 8.121 | 8.741 | 728.0 | yes / 0 / 0 | yes |
| RTX 5070 Ti | FlashDepth-S | FP16 | 361.22 | 2.768 | 3.094 | 108.0 | yes / 0 / 0 | yes |
| RX 9060 XT | DA3-SMALL | FP16 | 114.44 | 8.738 | 10.111 | 375.9 | yes / 0 / 0 | yes |
| RX 9060 XT | DA3MONO-LARGE | FP16 | 27.79 | 35.980 | 36.480 | 997.1 | yes / 0 / 0 | yes |
| RX 9060 XT | FlashDepth-S | FP16 | 107.83 | 9.274 | 10.139 | 106.4 | yes / 0 / 0 | yes |

完整逐次 timing、分位数和 provider 信息见 `state-nvidia.json` / `state-amd.json`。

## 深度图前后对比

### DA3MONO-LARGE

修复前 / 修复后（NVIDIA）：

![DA3MONO before NVIDIA](visuals/before/nvidia/DA3MONO-LARGE.png)
![DA3MONO after NVIDIA](visuals/after/nvidia/DA3MONO-LARGE.png)

修复前 / 修复后（AMD）：

![DA3MONO before AMD](visuals/before/amd/DA3MONO-LARGE.png)
![DA3MONO after AMD](visuals/after/amd/DA3MONO-LARGE.png)

### DA3-SMALL

![DA3-SMALL before NVIDIA](visuals/before/nvidia/DA3-SMALL.png)
![DA3-SMALL after NVIDIA](visuals/after/nvidia/DA3-SMALL.png)

### FlashDepth-S

![FlashDepth before NVIDIA](visuals/before/nvidia/FlashDepth-S.png)
![FlashDepth after NVIDIA](visuals/after/nvidia/FlashDepth-S.png)

### GUI debug preview after fix

Depth strength 0.25，display-only gamma 已生效；真实 DIBR response 未改变。

![DA3MONO debug preview](visuals/after/nvidia/DA3MONO-LARGE-debug-preview.png)
![FlashDepth debug preview](visuals/after/nvidia/FlashDepth-S-debug-preview.png)

## AMD 量化准入门槛

本次报告只建立修复后的 FP16 baseline。后续 AMD INT8/FP8/INT4/MXFP4 候选必须同时满足：

- 原始输出与 FP16 结构有效：无 NaN、Inf、最终零值；
- 深度图通过视觉与 detail-noise gate；
- GPU-only，不允许 CPU fallback；
- FPS 高于本报告对应模型的 FP16 baseline，否则不进入 UI。

因此 AMD 量化若没有速度收益，将不暴露到 Precision 菜单。
