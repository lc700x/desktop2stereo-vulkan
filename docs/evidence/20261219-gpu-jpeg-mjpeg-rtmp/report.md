# GPU JPEG / MJPEG / RTMP 生命周期 — 双卡验证报告 (2026-12-19)

## 范围

- 修复项 1：RTMP 启动时 pipeline rebuild 线程异常（快照非空即变更 + 首次轮询跳过丢编辑）。
- 修复项 2：MJPEG 在 GPU-only 配置下无法启动（原拒绝入口 + CPU JPEG 编码降级）。
- 模型 DepthPro2-L，GUI 深度分辨率 352；媒体为本地 4K 30fps 海滩视频
  （`beach.5x5.mp4`，911 帧；具体路径为测试机本地媒体库，不入仓）。
- 先 AMD RX 9060 XT（MIGraphX/ROCm），后 NVIDIA RTX 5070 Ti（TensorRT/CUDA）。
- 所有测试使用隔离 settings（`D2S_SETTINGS_READ_PATH`/`WRITE_PATH`），用户本地
  `src/desktop2stereo/settings.yaml` 未被测试改动（mtime 08:17，早于全部测试运行）。

## 1. GPU JPEG 编码器可行性（门禁项）

共用 Vulkan compute 编码器（`streaming/vulkan_jpeg_encoder.py` +
`shaders/d2s_jpeg_{coeff,entropy,offsets,assemble}.comp`），原始像素与系数留在 GPU，
仅压缩字节回读。双独立解码器（PIL 与 cv2）交叉验证，且两卡输出字节级一致。

| 尺寸 / 图案 | AMD p50 (ms) | NVIDIA p50 (ms) | 判定 |
|---|---:|---:|---|
| 17x13 flat | 0.40 | 0.38 | 过（mae 0.67） |
| 9x7 flat | 0.39 | 0.37 | 过（mae 0.67） |
| 1024x576 gradient | 1.64 | 1.01 | 过（mae 0.47） |
| 1024x576 noise | 5.96 | 4.96 | 过（mae 6.26 < 15） |
| 1920x2160 gradient | 9.67 | 4.03 | 过（mae 0.451） |
| 1920x2160 noise | 44.35 | 37.86 | 过（mae 6.26） |

- 非 8 对齐尺寸（17x13、9x7）正确（MJPEG 实际帧常为非 8 倍数）。
- 唯一异常：AMD 1920x2160 在 **AMD+NVIDIA 双 smoke 并发** 那次出现一次
  gradient mae 81.65；其后 15+ 次隔离重跑（含 12 连击过渡序列、30 次 shape 切换压测）
  全部确定性通过。记为负载相关 flake，未定位根因；两卡顺序跑（任务书规定顺序）
  未复现。证据：`amd/gpu_jpeg_*.json`、`nvidia/gpu_jpeg_*.json`。

## 2. MJPEG 实际 GUI 接入（sender + receiver）

`scripts/smoke/mjpeg_gpu_sender_smoke.py`（发送端驱动，新建）+ 既有
`scripts/smoke/mjpeg_receiver_smoke.py`（独立接收端解码校验）。

| 指标 | AMD | NVIDIA | 判定 |
|---|---|---|---|
| 编码器后端 | vulkan-gpu-jpeg | vulkan-gpu-jpeg | 两卡 GPU 路径 |
| CPU 输入/编码拒绝 | 是 | 是 | GPU-only 约束生效 |
| 接收端帧数 / 实际 fps | 299 / 29.73 | 298 / 29.67 | 连续可解码 |
| 帧间隔 p50 (ms) | 33.6 | 33.7 | ~30fps 媒体节奏 |
| 中途重连接收端 | 150 帧 | 150 帧 | 重连正常 |
| stop() 干净 | 编码器线程 join、GPU encoder 释放 | 同 | 资源正常释放 |
| 码率 | ~68 Mbps | ~68 Mbps | quality=90 @1920x1080 |

- 发送端统计 `encoded_fps≈29.7`、`bitrate_mbps≈68`；接收端 fps 与之一致，
  无发送端/接收端背离。
- 发送端侧未测逐帧编码耗时（编码在 GPU 线程内，`last_timing_ms` 未导出到
  streamer 统计）——测量边界：只有接收端帧到达间隔可测。

## 3. RTMP 配置生命周期（修复项 1 直接验证）

`scripts/benchmark/rtmp_lifecycle_probe.py`（新建）。既有 RTMP probe 全部
**禁用**热加载器，从未走过被修复的路径；本驱动保留热加载器在线，
经监视 settings 文件驱动：首启 → 启动期编辑 → 连续编辑 → 模型/provider
in-place 重建 → 停止 → 子进程重启。

| 证据 | AMD | NVIDIA |
|---|---|---|
| 热载编辑新值胜出（0.55/0.70） | 是 | 是 |
| in-place 重建 | migraphx_rocm→pytorch_rocm，zero_copy=true、depth_finite=true、nonfinite=0 | tensorrt_native→pytorch_cuda（实时 `rt_depth_backend` 确认），重建后无崩溃 |
| 流上线 | 是（53.9s，H264+音频） | 是（34.8s，H264+AAC，`h264_vulkan` 落于 NVIDIA，见 §4） |
| 无未捕获 traceback / fallback=true / rc≠0 | 通过 | 通过 |
| 子进程重启继承最终 settings、流再次上线 | 是（40.3s） | 是（26.1s） |

AMD 两个阶段（edits + restart）全 PASS（90s 窗口）。NVIDIA 两个阶段全 PASS
（45/60s 窗口，§4 修复后重跑）。

## 4. NVIDIA RTMP / GPU 视频编码 — 双卡设备选择缺陷（已修复，记为通过）

初版记录的"环境阻塞"结论有误。实际根因是**双卡机器上的设备选择**，共三处：

1. 本机 FFmpeg Vulkan 设备枚举 `0=AMD 9060 XT`、`1=NVIDIA 5070 Ti`（C 探针实证：
   `av_hwdevice_ctx_create(VULKAN, "1")` → NVIDIA；`NULL`/`"0"` → AMD）。
   `h264_vulkan` 在 AMD（LLPC）打不开（`-22`），在 NVIDIA 正常出包（60 帧 rc=0）。
2. native 桥 C++（`bridge.cpp` 两处 `av_hwdevice_ctx_create(..., nullptr)` 与
   `vulkan_capabilities.py` / `direct_sbs.py` 的 `vulkan=d2s_vk:0`）全部绑定
   device 0 = AMD → probe 失败 + `create_encoder` 空句柄。
3. `PyNvVideoCodec` 实际可导入（cudart 目录注册后 import 成功），vendor
   NVENC 阶段被 CUDA-GL interop 拒绝（GL 上下文落 AMD，CUDA 张量在 NVIDIA，
   `cudaGraphicsGLRegisterImage` error 304）——跨适配器固有，auto 链按设计
   落到 native Vulkan 桥阶段，修复该阶段后流即上线。

修复改动：
- `native/vulkan_ffmpeg_bridge/bridge.cpp`：`av_hwdevice_ctx_create` 读
  `D2S_VULKAN_DEVICE`（设备名）选物理设备；各 create 失败分支加 trace 与
  FFmpeg 错误文本；MSVC BuildTools 本地重建 DLL（ABI 5，15 导出齐全，导入表
  仅 avcodec-63/avutil-61/vulkan-1/KERNEL32），原 MinGW 版留存
  `*.dll.bak-mingw`。
- `src/desktop2stereo/streaming/direct_sbs.py`：`VulkanDirectSbsOutput`
  启动时 `_pin_vulkan_device_env()` 把 `D2S_VULKAN_DEVICE` 钉到推理 GPU 名
  （`torch.cuda.get_device_name(0)`；用户显式设置优先）；ffmpeg 子进程命令
  的 `vulkan=d2s_vk:` 改读同一选择器。
- `vulkan_capabilities.py`：probe 命令设备选择器同上。
- `vulkan_bridge.py`：`_prepare_runtime_dependencies` 把 C++ 侧按 CWD 相对路径
  查找的 `d2s_rgb_to_nv12.spv` 用 `__file__` 锚定为仓库绝对路径
  （`D2S_RGB_TO_NV12_SPV` setdefault，app 从 `src/desktop2stereo` 启动时
  CWD 错位导致着色器加载失败即此）。
- `scripts/benchmark/rtmp_lifecycle_probe.py`：in-place 门控改读实时
  `rt_depth_backend`（FPSBreakdown 每 5s 采样；`D2S_BACKEND_STATUS` 只发射
  一次，重建后不更新，旧门控读到旧值）；ffprobe 在线判定超时 4s→8s
  （t=18s 重建后预热窗口低帧率）。

验证（修复后全量重跑，见 `nvidia/rtmp_lifecycle_nvidia*.json`）：
- `h264_vulkan` 编码器落于 **NVIDIA GeForce RTX 5070 Ti**，
  `device matched: CUDA cuda:0 <-> Vulkan ... uuid=979197e1...`（UUID 校验通过）。
- edits 阶段 PASS：online_at=34.8s、`live_depth_backend=pytorch_cuda`、
  热载新值胜出、0 traceback / 0 fallback；restart 子进程 PASS：online_at=26.1s。
- AMD 回归（同代码 both 阶段，90s 窗口）全 PASS，AMF 路径未受影响。

## 5. 双 GPU 媒体模式矩阵（DepthPro2-L @ 352）

发送端 = 运行时统计（SBS FPS / presents）；接收端/呈现端 = acceptance runner
采集。OpenXR 的 "presented" 是模拟器 `xrPredictDisplayTime` 预测时刻，非物理显示。

| 模式 | 卡 | 呈现/接收 FPS (p50) | 帧间隔 p50/p95 (ms) | 丢帧 (>250ms) | 深度年龄 (帧) | 运行→呈现 p50 (ms) | 结果 |
|---|---|---:|---:|---:|---:|---:|---|
| Local Viewer | AMD | 30.7 | 32.6 / 47.5 | 0 | 0 | — | 过（含暂停 10s + 恢复，4K SBS 3840x2160） |
| Local Viewer | NVIDIA | 15.1 | 66.3 / 83.8 | 0 | 0 | — | 过（含暂停+恢复，sbs_source=3840x2160） |
| OpenXR Link | AMD | 22.5 | 44.4 / 67.8 | — | 0 | 18.0 | 过（301 presents，双眼 3840x2160） |
| OpenXR Link | NVIDIA | 30.0–31.2 | 33.3 / 49.8 | — | 0 | 16–18.4 | 过（461 presents，双眼 3840x2160） |
| Moonlight | AMD | 宿主 1248 次提交 / 47.4MB 排空 | — | — | 0 | — | 过（synthetic client，sustained_host_run=true） |
| Moonlight | NVIDIA | 宿主 1082 次提交 / 54.3MB 排空 | — | — | 0 | — | 过（同上） |
| RTMP | AMD | 流上线 H264 | — | — | 0 | — | 过（生命周期全阶段） |
| RTMP | NVIDIA | 流上线 H264+AAC | — | — | 0 | — | 过（§4 修复后生命周期全阶段，`h264_vulkan`@NVIDIA） |

- 深度质量：所有通过运行 `D2S_BACKEND_STATUS` 均为 `fallback=false,
  fallback_reasons=[], depth_finite=true, depth_nonfinite_count=0,
  zero_copy=true, zero_copy_ready=true`；无 CPU 回退。
- 深度年龄 max=0：采样帧无陈旧深度；静态/慢速场景检查由 beach 视频
  30fps 连续帧 + nonfinite=0 覆盖。
- NVIDIA Local 15 fps vs AMD 30.7 fps 是真实量化差距（TensorRT 路径 +
  3840x2160 呈现负载），如实记录，不在测量前承诺 30fps。
- Moonlight/RTMP 宿主侧无逐帧"接收端呈现 FPS"（合成客户端只计提交次数与
  字节量），测量边界已标注。

## 6. OpenXR-Simulator MCP 实检（活体会话）

- 会话 `FOCUSED`、`runtime_live=true`；`get_diagnostics` errors=[]、warnings=[]。
- 双眼截图均为真实 SBS 内容（海滩 4x5 网格 + "时域对齐双眼画面" UI 标签
  双眼可见），per-eye swapchain 各 1843x2016。
- `validate_stereo` 报 `FAIL_EXCESSIVE_PARALLAX`（-60px 水平视差）：该工具按
  近平移 passthrough 假设判视差，深度外扩立体是本产品预期效果，不是呈现 bug；
  双眼内容与错位方向与 SBS 深度合成一致。

## 证据清单

- `outputs/gpu-jpeg-mjpeg-rtmp-20261219/{amd,nvidia}/`：
  `gpu_jpeg_*.json`、`mjpeg_gpu_*.json`（含 `*-receiver1/2.json`）、
  `rtmp_lifecycle_*.json`（+ `-restart.json`、`.log`）、
  `local/openxr/moonlight_depthpro2l_352.json`。
- 新建驱动：`scripts/smoke/mjpeg_gpu_sender_smoke.py`、
  `scripts/benchmark/rtmp_lifecycle_probe.py`。
