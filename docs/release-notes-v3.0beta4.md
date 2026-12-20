# Desktop2Stereo v3.0beta4 发布公告

**Desktop2Stereo v3.0beta4 已发布：当前主线完整整合包、两张新一代 GPU 验收、BAT/pythonw 启动。** 本公告对比 v3.0beta3，汇总其后的用户可见更新。完整包以当前 `main` 应用源码为基线；beta3 包记录提交为 `956a7b820ee3791b5ac7f9466a6e667fbc5c7913`，当前 `main` 为 `d44979e73cc4f3a437aa371f73510e84931973ec`。应用内仍显示 `3.0beta`，发行标签为 `v3.0beta4`。仅本地生成，没有上传公开 Release。

🖥️ **本地 Viewer / 3D 播放** • 按检测到的媒体帧率调整桌面播放节奏，延后 seek 到可呈现边界，并改进 GPU 解码回退、媒体交互和 SBS 光标对齐。 • 本地 MP4V 与 H.264 测试视频均连续推进；D3D11VA 未返回预期纹理时回退到 FFmpeg 后继续播放。

🕶️ **OpenXR / Headset** • 完善空间屏幕移动、缩放、裁剪和房间校准交互；改进屏幕边缘、投影采样、桌面预览及会话退出。 • 当前 main 默认请求平面虚拟屏幕 Quad Reprojection；满足 runtime 与 GPU 源同步条件时，以左右眼各自的 Quad layer 提交；曲面屏使用 CylinderKHR。场景内容与不满足条件时的回退仍使用 Projection layer。

🧠 **Depth / 精度** • 校准 GPU Base/Large 精度组合，加入 TensorRT/MIGraphX INT8、FP8 与自动选择；量化路径按硬件支持、速度和深度图噪声门控，并修复 FP16 输出与 FlashDepth 精度问题。

🎬 **Moonlight / Streaming** • 修复 AMD 串流状态并提升主机侧稳定性；增加 Vulkan GPU JPEG 的 MJPEG 路径，并补充 macOS VideoToolbox RTMP sink。

📥 **Windows 便携版：当前 main 完整包** • 默认启动入口为 `Launch Desktop2Stereo.bat`，直接运行随包 `pythonw.exe`；包内不含 VBS。 • 复用现有 ROCm/CUDA Python 环境，requirements 与本机测试环境对齐：`setuptools==81.0.0`、`windows-capture==2.0.0`；WGC 复用已测试的 `wc-rocm==0.1.4` / `wc-cuda==0.1.4` wheel，不做原生重编译。 • 归档采用 7-Zip LZMA2 Ultra（`-mx=9 -ms=on -mmt=on`）。

| 变体 | 完整包 | 大小 | SHA256 |
|---|---|---:|---|
| NVIDIA CUDA 12.8 | [下载](../dist/windows-portable/v3.0beta4-full-current-main-bat-pythonw/Desktop2Stereo-v3.0beta4-cuda.7z) | 4,446,933,955 bytes | `96cc234d7e4d075e24e7c25c59cbc693143c35ae58d31d62c9b01529faa84f8a` |
| AMD ROCm RDNA1–3 | [下载](../dist/windows-portable/v3.0beta4-full-current-main-bat-pythonw/Desktop2Stereo-v3.0beta4-rocm-rdna1-3.7z) | 5,791,413,075 bytes | `009ea28d28ae8816d315ba99bfc09d59afea463c77c4addb2f42189280120179` |
| AMD ROCm gfx1200/gfx1201 | [下载](../dist/windows-portable/v3.0beta4-full-current-main-bat-pythonw/Desktop2Stereo-v3.0beta4-rocm-gfx1200-gfx1201.7z) | 4,084,920,767 bytes | `31a66b13f0b8fb521357ba36830f0b6eed85847b5e844b4ecdc906005962fdea` |

SHA256 清单：[`SHA256SUMS.txt`](../dist/windows-portable/v3.0beta4-full-current-main-bat-pythonw/SHA256SUMS.txt)。逐文件 beta3 → beta4 对比：[`SOURCE_DIFF.md`](../dist/windows-portable/v3.0beta4-full-current-main-bat-pythonw/SOURCE_DIFF-v3.0beta3-to-v3.0beta4.md) / [`SOURCE_DIFF.json`](../dist/windows-portable/v3.0beta4-full-current-main-bat-pythonw/SOURCE_DIFF-v3.0beta3-to-v3.0beta4.json)。每个变体 beta3 有 1,293 个应用文件，beta4 有 1,326 个：1,144 个未变、52 个新增、130 个哈希变化、19 个移除。beta4 源树不含 `.tmp`、`.scratch`、`outputs`、日志和 Python bytecode。

🧪 **测试反馈 / 已知限制** • RTX 5070 Ti CUDA 编译、NVDEC 本地 H.264 播放及 NVENC Moonlight 主机验收通过；RX 9060 XT ROCm 编译和 WGC 屏幕捕获通过。 • 两张卡的 WGC monitor capture 分别收到 214 帧（约 28.3 FPS）和 265 帧（约 34.7 FPS）。 • RX 9060 XT + 本机 OpenXR-Simulator 的真实 App H.264 实跑 `rc=0`、548 次呈现；遥测为 `screen_quad_requested=1`、`screen_quad_active=0`、`projection_layout=per_eye`、两张 per-eye swapchain，因此该 simulator 实际使用 Projection 路径。真 VDXR/头显 Quad 激活状态尚未验证。 • RDNA1–3 变体在 gfx1200 主机上的 GPU 编译检查按目标架构范围跳过。 • Moonlight 真实头显发现、配对和播放仍需设备复核。

完整 package probe、依赖检查、Sunshine 运行验证和 GPU 编译报告见 [`validation-report.json`](../dist/windows-portable/v3.0beta4-full-current-main-bat-pythonw/validation-report.json)；详细硬件记录见 [`hardware-smoke.txt`](../dist/windows-portable/v3.0beta4-full-current-main-bat-pythonw/hardware-smoke.txt)。完整 pytest：4,054 passed、99 skipped、2 个既有 `mss.mss` deprecation warnings。
