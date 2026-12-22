# Desktop2Stereo v3.0beta4 增量补丁：竖向曲面与快速切换修复

本地增量 ZIP 补丁（未上传 GitHub Release），适用于已安装的 `v3.0beta4` Windows 便携版三个变体（CUDA / ROCm RDNA1–3 / ROCm gfx1200–gfx1201）。补丁仅替换 `src/desktop2stereo/` 下相对基线提交变化的 35 个应用文件，**不包含** Python 环境、`src/desktop2stereo/settings.yaml`、日志或模型权重。

- 基线提交：`989f4ccff40eaa2e795ae2b0611ad68c4b971d5d`（`v3.0beta4` 完整包）
- 补丁提交：`5f49f432`（`main`）
- 交付目录：[`dist/windows-portable/v3.0beta4-vertical-curve-hotfix/`](../dist/windows-portable/v3.0beta4-vertical-curve-hotfix/)
- 一键下载包：[`Desktop2Stereo-v3.0beta4-vertical-curve-hotfix-package.zip`](../dist/windows-portable/v3.0beta4-vertical-curve-hotfix/Desktop2Stereo-v3.0beta4-vertical-curve-hotfix-package.zip)（5,192,613 bytes，SHA256 `0903fc2e72061e30883dadbb883e4b42319b5a7e6d8f59c66315c43f3e01ef7f`）
- 核心补丁：[`Desktop2Stereo-v3.0beta4-vertical-curve-hotfix.zip`](../dist/windows-portable/v3.0beta4-vertical-curve-hotfix/Desktop2Stereo-v3.0beta4-vertical-curve-hotfix.zip)（5,203,781 bytes，SHA256 `e4080ddf67b6b9943db83dc5a59be8db8e75b30ee0e4808e6ef7f74f5abca45b`）
- 清单与校验：[`PATCH_MANIFEST.json`](../dist/windows-portable/v3.0beta4-vertical-curve-hotfix/PATCH_MANIFEST.json)、[`PATCH_SHA256SUMS.txt`](../dist/windows-portable/v3.0beta4-vertical-curve-hotfix/PATCH_SHA256SUMS.txt)

## 内容

- 新增共享 Screen shape 菜单 `Vertical` 开关，方向持久化到 `OpenXR Screen States.curve_axis`，平面模式禁用置灰但保留方向记忆，Reset 回横向；竖向曲率按屏幕高度计算，屏幕层保持 `CylinderKHR` 滚转 +90° 并纵向转置交换链。
- 恢复 `Veil` 参考几何与边缘保真取色（含软边 `0.062` 内缩），修复曲面 Veil 侧壁射线折线；`Glow/Veil` 与屏幕 Quad/CylinderKHR 分离渲染且相对位置不变。
- 修复快速反复切换曲面/平面与竖向开关时 VDXR 的 `LayerLimitExceededError` / `VkErrorDeviceLost`：Quad 与 Glow Quad 交换链按尺寸短时缓存复用，图层数超限时自动裁剪可选图层，设备丢失时短路终止。
- 包含 `main` 相对 `v3.0beta4` 的其他应用修复（空间面板/Y 快捷键、6DoF 控制器与房间锚点、Horizon Link Vulkan 提交、Glow 启动追踪、同屏实时光标对齐等）。

## 安装与回滚

1. 将 `Desktop2Stereo-v3.0beta4-vertical-curve-hotfix.zip`、`.sha256`、`PATCH_MANIFEST.json`、`PATCH_SHA256SUMS.txt`、`patch-files.txt`、`apply-hotfix.ps1`、`apply-hotfix.bat` 和 `README-增量补丁.txt` 复制到现有便携版根目录（含 `PORTABLE_MANIFEST.json`）。
2. 运行 `apply-hotfix.bat`：校验 ZIP SHA256，备份原文件与 `pip freeze` 至 `rollback\<版本>-<时间>`，解压覆盖并逐文件校验哈希。
3. 失败时从对应 `rollback` 目录恢复。

## 验收

- 本地 OpenXR-Simulator（RX 9060 XT / ROCm 与 CUDA 两条路径）：竖向 CylinderKHR 四象限朝向、`check_veil_seam.py` 双眼 6 射线与四角全过、边界直线拟合最大残差 ≤0.995 px、持久化重载恢复；10 次 0.25 秒间隔快速切换全部成功，Quad 交换链仅创建 2 次、复用 9 次，无设备丢失。
- 详细日志、截图与量化数据见 [`docs/evidence/20261222-veil-edge-color.md`](20261222-veil-edge-color.md)。
- 已知限制：ROCm HIP→Vulkan 外部内存复制在本机 LUID 不匹配时回退为主机暂存，`screen_light=(0.0, 0.0, 0.0)`，因此 ROCm 后端下 Veil 光幕颜色偏暗（几何与竖向曲面正确）；Veil 边缘颜色验收使用 `D2S_VULKAN_GPU_BACKEND=vulkan_host`。
