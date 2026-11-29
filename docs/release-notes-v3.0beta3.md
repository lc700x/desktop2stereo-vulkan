# Desktop2Stereo v3.0beta3 发布公告

🦉 **Desktop2Stereo v3.0beta3 已发布：更稳的 3D 播放、单 SBS OpenXR、更多深度模型与 Windows 覆盖升级补丁。** 本次汇总 2026-10-31 之后的用户可见更新；Windows 便携版已在本地生成 NVIDIA CUDA 与 AMD ROCm 两套 GPU 路线。

构建：`2026-11-29-58b6adc`（源码提交 `58b6adc452220a9b897d5e1ac1e88c80ff08ddf1`）。

🖥️ **本地 Viewer / 3D 播放** • **缓冲式 HDR 3D 播放器** — 新增带缓冲的媒体播放链路、媒体浏览器、进度/音量控制与音画同步处理。 • **稳定播放节奏** — 媒体帧池、精确深度复用、40/120 FPS 节奏策略与端到端时序观测，减少卡顿和撕裂。 • **独占捕获与立体光标** — 支持独占捕获，立体光标已烘焙进 SBS 输出。 • **跨显示器界面修复** — 日志面板滚动条与可调整面板对齐，媒体选择窗口保持前台。

🕶️ **OpenXR / Headset** • **单 SBS Projection 定稿** — 单张 `2×eye_width` swapchain 同时承载左右眼， Quest/VDLR 路径已完成 A/B 与菜单适配。 • **桌面与 XR 菜单统一** — GUI 与 OpenXR 设置菜单布局、空间面板和媒体控制保持一致。 • **AMD 启动稳定性** — 修复 SteamVR 在 AMD 平台的启动问题，并改善姿态抖动下的投影采样。 • **界面与视角** — 曲面 FPS 状态面板尺寸、媒体浏览器行列点击与宽高比修正。

🧠 **Depth / 模型** • **新模型家族** — 加入 DepthPro2-S/B/L/H、MoGe3-L/G 与 FlashDepth-S/L/Full，共 46 个可选模型条目。 • **直接下载** — GUI 新增 Download Model，DepthPro2 使用公开 HF 镜像，无需 token；共享权重按前缀隔离。 • **输出语义规范化** — 深度输出在 DIBR 前统一 canonicalize，避免方向/尺度错误。 • **NVIDIA / AMD / Apple** — TensorRT、MIGraphX/Triton 与 CoreML 路径的兼容性和缓存策略持续收敛。

🎬 **Moonlight / Streaming** • **随包 Sunshine** — Windows/macOS 便携包内含 Sunshine 主机与 D2S GPU 编码器，使用 4 位 PIN 配对。 • **AMD AMF 稳定性** — 修复 AMF 编码卡顿与串流停滞，减少重连节奏问题。 • **macOS 直通媒体** — 完成直接媒体与串流管线，Metal viewer 保持 SBS 在全屏应用之上。

📥 **下载 v3.0beta3 Windows 便携版** • **NVIDIA CUDA 12.8** — [Desktop2Stereo-2026-11-29-58b6adc-cuda.7z](F:/desktop2stereo-vulkan/dist/windows-portable/2026-11-29-58b6adc/Desktop2Stereo-2026-11-29-58b6adc-cuda.7z)（`dae6cb4f33cd69dc0054d0fc9f8f442263ff04d1c64cf60b5c572e36584aab12`） • **AMD ROCm RDNA1–3** — [Desktop2Stereo-2026-11-29-58b6adc-rocm-rdna1-3.7z](F:/desktop2stereo-vulkan/dist/windows-portable/2026-11-29-58b6adc/Desktop2Stereo-2026-11-29-58b6adc-rocm-rdna1-3.7z)（`d15269259b9fd930e297ee97c6817f83882d88ae8facbde19158513a8b006392`） • **AMD ROCm gfx1200 / gfx1201** — [Desktop2Stereo-2026-11-29-58b6adc-rocm-gfx1200-gfx1201.7z](F:/desktop2stereo-vulkan/dist/windows-portable/2026-11-29-58b6adc/Desktop2Stereo-2026-11-29-58b6adc-rocm-gfx1200-gfx1201.7z)（`3cf67b05836053d447617bdc47eb7206cb15bc48b16776e2f8300c7bd45379b8`） 每个压缩包均包含内置 Python 3.12.10、GPU 运行依赖、应用与 Moonlight 资产、离线 Distill Base 权重、依赖清单和校验报告；显卡驱动与 OpenXR 头显运行时由目标机器提供。

🩹 **覆盖升级补丁：不含 Python 环境，其他文件全量覆盖** • [CUDA 覆盖包](F:/desktop2stereo-vulkan/dist/windows-portable/2026-11-29-58b6adc/Desktop2Stereo-v3.0beta3-cuda-no-python.7z)（`f99378af5f55ec1c8d8fd23d651deecc2c9bc3d612e5f4330673c591b4b299bb`） • [ROCm RDNA1–3 覆盖包](F:/desktop2stereo-vulkan/dist/windows-portable/2026-11-29-58b6adc/Desktop2Stereo-v3.0beta3-rocm-rdna1-3-no-python.7z)（`adc41b0321cf0425f91e0a4395f0a8e47d86fc74da5bdd82859fa68757fdaf8e`） • [ROCm gfx1200/gfx1201 覆盖包](F:/desktop2stereo-vulkan/dist/windows-portable/2026-11-29-58b6adc/Desktop2Stereo-v3.0beta3-rocm-gfx1200-gfx1201-no-python.7z)（`95100dac8b111d93d06e6d00bdb83432d8cac6c1b9fd95ef3ff355ae394dfd0e`） 配套脚本会先校验 SHA256、备份原文件与 pip freeze，再解压覆盖并用便携包内置 pip 从官方源更新依赖；失败时可从 `rollback/` 目录恢复。

⚠️ **测试反馈 / 已知限制** • Moonlight XR 客户端连接与画面仍需在头显端复核；主机侧编码与串流已可用。 • OpenXR Screen Quad 仍保持禁用，推荐使用单 SBS Projection 路径。 • 公告版本为 `v3.0beta3`；应用内显示版本仍为 `3.0beta`。

欢迎在 Shift / Discord 反馈实际设备上的表现，尤其是 AMD RDNA、gfx1200/gfx1201、RTX 2070 与 Quest/VDLR 组合。
