# Desktop2Stereo v3.0beta4 Windows 增量更新

v3.0beta4 在现有 v3.0beta3 Windows 便携包上更新 Windows Capture 运行库和启动入口。本次复用 beta3 完整包，仅提供按 GPU 变体选择的增量补丁；应用内 `VERSION` 仍为 `3.0beta`。beta3 基线提交为 `956a7b820ee3791b5ac7f9466a6e667fbc5c7913`，增量构建工具提交为 `56861fc9a6e9198d98efbee71077a8856dbbcad1`。补丁仅在本地生成，没有上传公开 Release。

## 更新内容

- **隐藏 CMD 启动**：安装补丁后双击 `Launch Desktop2Stereo.vbs`，启动过程不显示 CMD 窗口；`Launch Desktop2Stereo.bat` 保留用于控制台诊断。启动输出记录到 `src/desktop2stereo/logs/launcher_stdout.log` 和 `launcher_stderr.log`。
- **Windows Capture 运行库**：CUDA 变体更新到 `wc-cuda==0.1.4`，两个 ROCm 变体更新到 `wc-rocm==0.1.4`，对应 `src/python3_cuda` 与 `src/python3` 测试环境。共同的 `windows-capture==2.0.0` 在两个测试环境中一致，beta3 包也已是该版本。补丁同步放入对应 requirements 和解析依赖清单，并删除旧 `0.1.3` dist-info 元数据。
- **最大压缩**：beta4 增量归档使用 7-Zip LZMA2 Ultra，参数为 `-mx=9 -ms=on -mmt=on`。beta3 的完整便携包保持原样。

## 增量包

| 变体 | 文件 | 大小 | SHA256 |
|---|---|---:|---|
| NVIDIA CUDA 12.8 | [下载补丁](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta4/Desktop2Stereo-v3.0beta4-cuda-wgc-update.7z) | 171,099 bytes | `8d919d1f641604ddd977848f88ef20ae49f5c90d8aea3a752976006e88de5c5e` |
| AMD ROCm RDNA1–3 | [下载补丁](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta4/Desktop2Stereo-v3.0beta4-rocm-rdna1-3-wgc-update.7z) | 175,492 bytes | `1754ce0fc7ae2207600269e31ef9c198b571f3aba0d015b28a3247f4bec3ff67` |
| AMD ROCm gfx1200/gfx1201 | [下载补丁](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta4/Desktop2Stereo-v3.0beta4-rocm-gfx1200-gfx1201-wgc-update.7z) | 175,354 bytes | `0d92fa8c8e95548eb7e2d92ae88fe5f6677254a211bd1e9b0c99e56976d26397` |

SHA256 清单：[UPDATE_SHA256SUMS.txt](F:/desktop2stereo-vulkan/dist/windows-portable/v3.0beta4/UPDATE_SHA256SUMS.txt)。每个变体另有 `UPDATE_MANIFEST-<variant>.json`，记录更新文件哈希、测试 Python 环境及版本。

## 应用与回滚

先退出 Desktop2Stereo，并解压对应的 v3.0beta3 完整包。将 beta4 目录中的 `apply-wgc-update.ps1`、`rollback-wgc-update.ps1`、对应的 `.bat`、`.7z`、`.sha256`、`hotfix-files-<variant>.txt`、`UPDATE_MANIFEST-<variant>.json` 和 `tools/7z` 复制到便携包根目录，再运行 `apply-wgc-update-<variant>.bat`。脚本校验 SHA256 和 beta3 变体，在覆盖前备份文件，并确认更新后的文件哈希。

回滚时运行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\rollback-wgc-update.ps1 `
  -RollbackDirectory .\rollback\beta4-wgc-<variant>-<timestamp> `
  -Variant <variant>
```

## 验收

- **GUI Local Viewer 屏幕捕获**：使用默认 `ZipDepth-Small`、分辨率 512、RX 9060 XT 与 `WindowsCaptureROCm`，输入主屏幕并在 VITURE 输出屏看到 SBS 桌面画面。状态显示 MIGraphX ROCm、ROCm Triton、无 CPU 回读、无 GPU 拷贝和无运行时回退。
- **GUI 本地视频播放**：H.264 测试视频在 SBS 查看器中显示，帧号和视频时间持续推进。D3D11VA 解码未返回预期纹理格式，播放器自动回退到 FFmpeg 后继续播放；默认的视频解码回退路径正常工作。
- **Moonlight**：GUI 成功启动 Sunshine；合成客户端测试完成 H.264、1920×1080、30 Mbps 握手，捕获约 30 FPS，提交 1,042 帧并读取 61,654,282 字节编码数据，持续主机测试通过。
- 三个 beta4 归档均通过 `7z t`；三个变体都完成了基于 beta3 文件的补丁应用、文件哈希检查和回滚演练。另对 beta3 RDNA1–3 完整包做了解压更新实测：包内 `python.exe` 导入 `windows-capture==2.0.0` 与 `wc-rocm==0.1.4`，`main.py --probe` 返回 0，随后回滚恢复了 beta3 元数据。

本机已有另一个 Sunshine 服务占用默认端口，D2S 自动选择 `48089`。合成客户端验证了主机侧编码桥，真实 Moonlight 头显客户端的发现、配对和播放仍需目标设备复核。
