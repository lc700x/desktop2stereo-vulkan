# Desktop2Stereo v3.0beta4 Windows 当前主线整合包

v3.0beta4 是以当前 `main` 为应用源码基线重新生成的完整 Windows 便携版，不依赖 beta3 安装目录中的旧应用文件。beta3 发行包记录的应用提交为 `956a7b820ee3791b5ac7f9466a6e667fbc5c7913`；当前 `main` 为 `d44979e73cc4f3a437aa371f73510e84931973ec`。整合包所含应用源码与当前 `main` 相同。发布构建与依赖修正提交为 `989f4ccff40eaa2e795ae2b0611ad68c4b971d5d`。应用内 `VERSION` 仍显示 `3.0beta`，`v3.0beta4` 是发行标签。本次仅生成本地文件，不上传公开 Release。

## 更新内容

- **🖥️ Viewer 与视频**：改进播放帧率与桌面捕获帧率的解耦、自动帧率选择、GPU 解码回退和延迟 seek；对齐 SBS 光标叠加区域与媒体交互，修复拖动进度时等待下一帧的行为。
- **🕶️ OpenXR**：继续完善空间屏幕移动、缩放、裁剪和房间校准控制；改进屏幕边缘、投影采样、桌面预览和会话退出。保留 beta3 的单 SBS Projection 路径。
- **🧠 深度与精度**：扩展并校准 GPU Base/Large 精度组合，加入 TensorRT/MIGraphX INT8、FP8 与自动选择；量化路径按硬件支持、速度和深度图噪声门控，修复 FP16 输出和 FlashDepth 精度回归。
- **🎬 串流**：修复 AMD 串流与延迟状态，增加 Vulkan GPU JPEG 的 MJPEG 路径，并补充 macOS VideoToolbox RTMP sink。
- **🪟 Windows 便携启动与 WGC**：`Launch Desktop2Stereo.bat` 直接调用内置 `pythonw.exe`，启动 GUI 后立即退出批处理，不再附带 VBS。完整包内 `windows-capture==2.0.0`，ROCm 环境复用 `wc-rocm==0.1.4` wheel，CUDA 环境复用 `wc-cuda==0.1.4` wheel；公共 requirements 与两个测试环境的 `setuptools==81.0.0` 约束已同步。
- **📦 三种完整包**：重新整合 CUDA 12.8、ROCm RDNA1–3、ROCm gfx1200/gfx1201 当前源码、离线模型、运行依赖和复用后的 Python 环境。归档使用 7-Zip LZMA2 Ultra，参数 `-mx=9 -ms=on -mmt=on`。

## 完整包与 SHA256

完整包位于 `dist/windows-portable/v3.0beta4-full-current-main-bat-pythonw/`。每个归档都经过 7-Zip 解压完整性检查、跨盘符 relocation、依赖检查、应用 probe、Sunshine 运行检查和 GPU 编译冒烟；具体报告在同目录 `validation-report.json`，文件哈希在 `SHA256SUMS.txt`，本机 GPU 和 GUI 验收记录在 `hardware-smoke.txt`。

| 变体 | 归档 | 大小 | SHA256 |
|---|---|---:|---|
| NVIDIA CUDA 12.8 | `Desktop2Stereo-v3.0beta4-cuda.7z` | 4,446,933,955 bytes | `96cc234d7e4d075e24e7c25c59cbc693143c35ae58d31d62c9b01529faa84f8a` |
| AMD ROCm RDNA1–3 | `Desktop2Stereo-v3.0beta4-rocm-rdna1-3.7z` | 5,791,413,075 bytes | `009ea28d28ae8816d315ba99bfc09d59afea463c77c4addb2f42189280120179` |
| AMD ROCm gfx1200/gfx1201 | `Desktop2Stereo-v3.0beta4-rocm-gfx1200-gfx1201.7z` | 4,084,920,767 bytes | `31a66b13f0b8fb521357ba36830f0b6eed85847b5e844b4ecdc906005962fdea` |

beta3 → beta4 的应用文件逐项 SHA256 对比见 `SOURCE_DIFF-v3.0beta3-to-v3.0beta4.md` 和 `.json`；每个变体另有 `SOURCE_SHA256SUMS-<variant>.txt`。三个变体均为 beta3 1,293 个文件对 beta4 1,326 个文件：1,144 个未变、52 个新增、130 个哈希变化、19 个移除。beta4 源树排除了本机 `.tmp`、`.scratch`、`outputs`、日志和 Python bytecode。

## 验收

- 默认 `ZipDepth-Small`、512 分辨率下，GUI Local Viewer 捕获主显示器并向 SBS 输出屏显示画面；使用 ROCm/MIGraphX，运行遥测无 CPU 回读、无 GPU 拷贝、无运行时回退。
- H.264 本地视频在 SBS 查看器中正常显示且时间戳持续推进。D3D11VA 解码未返回目标纹理格式，播放器自动回退到 FFmpeg 后继续播放。
- Moonlight GUI 模式启动 Sunshine；本地合成客户端完成 H.264 1920×1080、30 Mbps 握手，提交 1,042 帧并接收 61,654,282 字节编码数据。真实头显端发现、配对和播放仍需在设备上确认。
- CUDA 包在 RTX 5070 Ti 上通过 CUDA 12.8/Torch 编译冒烟；gfx1200/gfx1201 包在 RX 9060 XT 上通过 ROCm 编译冒烟。RDNA1–3 包完成依赖、应用 probe 与 Sunshine 验证；因测试主机 gfx1200 不属于该变体，RDNA GPU 编译冒烟按构建器策略跳过。
- 直接 WGC 屏幕捕获冒烟：RTX 5070 Ti / `wc_cuda==0.1.4` 在 monitor 1 收到 214 帧（约 28.3 FPS）；RX 9060 XT / `wc_rocm==0.1.4` 收到 265 帧（约 34.7 FPS）。
- RTX 5070 Ti 的 Local Viewer/H.264 验收 `rc=0`，451 次捕获、424 次呈现，NVDEC 解码；Moonlight/NVENC 合成客户端提交 2,683 帧并收到 165,316,557 字节，约 30 FPS、0 dropped。
- 从 BAT/pythonw 完整包启动 GUI 后，Run Mode 下拉菜单可打开并切换到 Local Viewer，随后恢复原始 OpenXR Link；窗口关闭后设置值仍为 OpenXR Link。
- 使用 `XR_RUNTIME_JSON` 指向本机 OpenXR-Simulator，Vulkan smoke 在 RX 9060 XT 上提交 1,798 帧；runtime diagnostics 没有 errors 或 warnings。该 smoke 提交 clear-color 投影，没有立体场景几何，因此 simulator 的视差分析按预期为 inconclusive。
- 完整测试集：`src/python3/python.exe -m pytest -q`，4,054 passed、99 skipped、2 个既有 `mss.mss` deprecation warnings。

本机已有另一个 Sunshine 服务占用默认端口，因此 D2S 使用备用端口 `48089`。测试视频的 D3D11VA 回退已如实记录，播放路径继续正常。
