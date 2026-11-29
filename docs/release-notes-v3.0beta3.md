# Desktop2Stereo v3.0beta3 发布公告

🦉 **Desktop2Stereo v3.0beta3 已发布：更稳的 3D 播放、单 SBS OpenXR、更多深度模型与 Windows 覆盖升级补丁。** 本次汇总 2026-10-31 之后的用户可见更新；Windows 便携版已在本地生成 NVIDIA CUDA 与 AMD ROCm 两套 GPU 路线。

构建：`v3.0beta3`（源码提交 `956a7b820ee3791b5ac7f9466a6e667fbc5c7913`）。

🖥️ **本地 Viewer / 3D 播放** • **缓冲式 HDR 3D 播放器** — 新增带缓冲的媒体播放链路、媒体浏览器、进度/音量控制与音画同步处理。 • **稳定播放节奏** — 媒体帧池、精确深度复用、40/120 FPS 节奏策略与端到端时序观测，减少卡顿和撕裂。 • **独占捕获与立体光标** — 支持独占捕获，立体光标已烘焙进 SBS 输出。 • **跨显示器界面修复** — 日志面板滚动条与可调整面板对齐，媒体选择窗口保持前台。

🕶️ **OpenXR / Headset** • **单 SBS Projection 定稿** — 单张 `2×eye_width` swapchain 同时承载左右眼， Quest/VDLR 路径已完成 A/B 与菜单适配。 • **桌面与 XR 菜单统一** — GUI 与 OpenXR 设置菜单布局、空间面板和媒体控制保持一致。 • **AMD 启动稳定性** — 修复 SteamVR 在 AMD 平台的启动问题，并改善姿态抖动下的投影采样。 • **界面与视角** — 曲面 FPS 状态面板尺寸、媒体浏览器行列点击与宽高比修正。

🧠 **Depth / 模型** • **新模型家族** — 加入 DepthPro2-S/B/L/H、MoGe3-L/G 与 FlashDepth-S/L/Full，共 46 个可选模型条目。 • **直接下载** — GUI 新增 Download Model，DepthPro2 使用公开 HF 镜像，无需 token；共享权重按前缀隔离。 • **输出语义规范化** — 深度输出在 DIBR 前统一 canonicalize，避免方向/尺度错误。 • **NVIDIA / AMD / Apple** — TensorRT、MIGraphX/Triton 与 CoreML 路径的兼容性和缓存策略持续收敛。

🎬 **Moonlight / Streaming** • **随包 Sunshine** — Windows/macOS 便携包内含 Sunshine 主机与 D2S GPU 编码器，使用 4 位 PIN 配对。 • **AMD AMF 稳定性** — 修复 AMF 编码卡顿与串流停滞，减少重连节奏问题。 • **macOS 直通媒体** — 完成直接媒体与串流管线，Metal viewer 保持 SBS 在全屏应用之上。

📥 **下载 v3.0beta3 Windows 便携版** • **NVIDIA CUDA 12.8** — [Desktop2Stereo-v3.0beta3-cuda.7z](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta3/Desktop2Stereo-v3.0beta3-cuda.7z)（`a24e9cf30c872ae28f179e00fcd6b783bcfca199dac43492554b8a6dcfcafda0`） • **AMD ROCm RDNA1–3** — [Desktop2Stereo-v3.0beta3-rocm-rdna1-3.7z](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta3/Desktop2Stereo-v3.0beta3-rocm-rdna1-3.7z)（`0fa93b7f0613c5c88549d6864237ed3167ef1ebada2e1b038e4227093b8732d6`） • **AMD ROCm gfx1200 / gfx1201** — [Desktop2Stereo-v3.0beta3-rocm-gfx1200-gfx1201.7z](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta3/Desktop2Stereo-v3.0beta3-rocm-gfx1200-gfx1201.7z)（`18c49ab876582a0849efeb0cc58cd1239556657cbce3e0a8ed62003e8a2dc772`） 每个压缩包均包含内置 Python 3.12.10、GPU 运行依赖、应用与 Moonlight 资产、离线 Distill Base 权重、依赖清单和校验报告；显卡驱动与 OpenXR 头显运行时由目标机器提供。

🩹 **覆盖升级补丁：不含 Python 环境，其他文件全量覆盖** • [CUDA 覆盖包](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta3/Desktop2Stereo-v3.0beta3-cuda-no-python.7z)（`fd2d7d8b3b562bce39641cfec19c592c7af219798655afe65739d3cd59e9e12d`） • [ROCm RDNA1–3 覆盖包](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta3/Desktop2Stereo-v3.0beta3-rocm-rdna1-3-no-python.7z)（`dac6be6e75f476f04317f133fb4d3061892f85308304572dd9349e946a07d6b8`） • [ROCm gfx1200/gfx1201 覆盖包](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta3/Desktop2Stereo-v3.0beta3-rocm-gfx1200-gfx1201-no-python.7z)（`22e09abb8b677b856134965362456660226c1c2a65e55f9eb8d40a703dd836ab`） 配套脚本会先校验 SHA256、备份原文件与 pip freeze，再解压覆盖并用便携包内置 pip 从官方源更新依赖；失败时可从 `rollback/` 目录恢复。

🔧 **增量修复补丁：只替换捕获后端和原生 WGC 模块** • [CUDA 增量包](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta3/Desktop2Stereo-v3.0beta3-cursor-hotfix-cuda.7z)（`fa4ff888191cd38ad7a5590275e3a278f745806fface2408934736827c24dc3d`） • [ROCm 增量包](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta3/Desktop2Stereo-v3.0beta3-cursor-hotfix-rocm-rdna1-3.7z)（`57d37c4d33e6e40162c9b542d4a14a6f64ea3c53737972851f7615c7a9ab558b`） • [gfx1200/gfx1201 增量包](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta3/Desktop2Stereo-v3.0beta3-cursor-hotfix-rocm-gfx1200-gfx1201.7z)（`57d37c4d33e6e40162c9b542d4a14a6f64ea3c53737972851f7615c7a9ab558b`） 将 `apply-hotfix-<变体>.bat`、`apply-hotfix.ps1`、`hotfix-files-<变体>.txt`、对应 `.7z`/`.sha256` 和 `tools/7z` 复制到现有便携包根目录运行即可；脚本会备份原文件，不替换 Python 环境。

⚠️ **测试反馈 / 已知限制** • Moonlight XR 客户端连接与画面仍需在头显端复核；主机侧编码与串流已可用。 • OpenXR Screen Quad 仍保持禁用，推荐使用单 SBS Projection 路径。 • 公告版本为 `v3.0beta3`；应用内显示版本仍为 `3.0beta`。

欢迎在 Shift / Discord 反馈实际设备上的表现，尤其是 AMD RDNA、gfx1200/gfx1201、RTX 2070 与 Quest/VDLR 组合。
