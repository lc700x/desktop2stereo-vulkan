from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from utils.cpu_warnings import describe_tensor, warn_cpu_operation

OnnxDtypeMode = Literal["auto", "fp16", "fp32"]

from .model_capabilities import FORCE_FP32_KEYWORDS
from .progress import activity_progress, progress_write, status_write


@dataclass(frozen=True)
class ExportDtypeChoice:
    dtype: object
    name: str
    reason: str


@dataclass(frozen=True)
class OnnxExportResult:
    output_path: Path
    dtype_name: str
    dtype_reason: str
    probe_reason: str
    size_mb: float


def choose_export_dtype(model_id: str, device, requested: OnnxDtypeMode) -> tuple[object, str, str]:
    import torch

    if requested == "fp16":
        return torch.float16, "fp16", "requested fp16"
    if requested == "fp32":
        return torch.float32, "fp32", "requested fp32"
    model_lower = model_id.lower()
    if device.type != "cuda":
        return torch.float32, "fp32", "auto: non-CUDA device"
    if "infinidepth" in model_lower:
        return torch.float32, "fp32", "auto: InfiniDepth requires fp32"
    if "depthpro2" in model_lower:
        return torch.float16, "fp16", "auto: DepthPro2 inverse-depth graph"
    if any(keyword in model_lower for keyword in FORCE_FP32_KEYWORDS):
        return torch.float32, "fp32", "auto: model requires fp32"
    return torch.float16, "fp16", "auto: CUDA default"


_EXPORT_RESULT_PREFIX = "[D2S_EXPORT_RESULT] "
_EXPORT_CHILD_CODE = f"""
import json, sys
request = json.load(sys.stdin)
sys.path[:] = request["sys_path"]
from stereo_runtime.onnx_export import export_depth_model_onnx
result = export_depth_model_onnx(**request["export"], isolate_gpu_crash=False)
print({_EXPORT_RESULT_PREFIX!r} + json.dumps(vars(result), default=str), flush=True)
"""


def _avx512_is_off() -> bool:
    """Return whether cuBLAS might crash here: it can use AVX-512 even when Windows reports it off."""
    pf_avx512f_instructions_available = 41
    return (
        os.name == "nt"
        and torch.version.cuda is not None
        and not ctypes.windll.kernel32.IsProcessorFeaturePresent(pf_avx512f_instructions_available)
    )


def _export_in_child_process(export_kwargs: dict) -> tuple[OnnxExportResult | None, bool]:
    """Export in a child process and return its result and whether it hit an illegal instruction.

    An illegal instruction ends the process and cannot be caught, so only a child can survive it.
    """
    result = None
    with subprocess.Popen(
        # faulthandler turns the illegal instruction into exit code 3.
        [sys.executable, "-X", "faulthandler", "-X", "utf8", "-c", _EXPORT_CHILD_CODE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        encoding="utf-8",
        errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as child:
        child.stdin.write(json.dumps({"sys_path": sys.path, "export": export_kwargs}, default=str))
        child.stdin.close()
        for line in child.stdout:
            if line.startswith(_EXPORT_RESULT_PREFIX):
                fields = json.loads(line.removeprefix(_EXPORT_RESULT_PREFIX))
                result = OnnxExportResult(**{**fields, "output_path": Path(fields["output_path"])})
            else:
                progress_write(line.rstrip("\n"))
    return result, child.returncode in (3, 0xC000001D)


def _extract_depth_output(output):
    import torch

    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "predicted_depth"):
        return output.predicted_depth
    if isinstance(output, dict) and "predicted_depth" in output:
        return output["predicted_depth"]
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    raise RuntimeError(f"unsupported model output type: {type(output).__name__}")


def probe_model_dtype(model, *, device, dtype, height: int, width: int) -> tuple[bool, str]:
    import torch

    dummy_factory = torch.rand if getattr(model, "rgb_input", False) or getattr(model, "zipdepth_rgb_input", False) else torch.randn
    dummy = dummy_factory(1, 3, height, width, device=device, dtype=dtype)
    try:
        model.eval()
        with torch.no_grad():
            output = model(pixel_values=dummy)
        depth = _extract_depth_output(output).detach().float()
        if depth.numel() == 0:
            return False, "empty output"
        warn_cpu_operation(
            "stereo_runtime.probe_model_dtype",
            "depth validity/range .item() sync",
            detail=describe_tensor(depth),
            key=f"stereo_runtime_probe_model_dtype_cpu_stats_{dtype}",
        )
        if not torch.isfinite(depth).all().item():
            return False, "output contains NaN or Inf"
        abs_max = float(depth.abs().max().item())
        value_range = float((depth.max() - depth.min()).abs().item())
        if abs_max == 0.0:
            return False, "output is all zero"
        if value_range < 1e-7:
            return False, f"output dynamic range too small: {value_range:.3e}"
        return True, f"ok: shape={tuple(depth.shape)} abs_max={abs_max:.6g} range={value_range:.6g}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


class DepthOnnxExportWrapper(torch.nn.Module):
    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        output = self.model(pixel_values=pixel_values)
        return _extract_depth_output(output)


class InfiniDepthOnnxExportWrapper(torch.nn.Module):
    def __init__(self, model, *, fp32: bool = False) -> None:
        super().__init__()
        self.model = model
        self.fp32 = bool(fp32)

    def forward(self, pixel_values):
        return self.model(pixel_values, fp32=self.fp32)


class ZipDepthOnnxExportWrapper(torch.nn.Module):
    zipdepth_rgb_input = True

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values)


class ZipDepthEncoderOnnxExportWrapper(torch.nn.Module):
    zipdepth_rgb_input = True

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        pixel_values = (pixel_values - self.model.mean) / self.model.std
        s_half, s_quarter, features = self.model.encoder(
            pixel_values,
            return_s_quarter=True,
        )
        return (s_half, s_quarter, *features)


class NativeDepthPro2OnnxExportWrapper(torch.nn.Module):
    rgb_input = True

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model.predict_inverse_depth(pixel_values)


class NativeMoGeOnnxExportWrapper(torch.nn.Module):
    rgb_input = True

    def __init__(self, model, *, target_resolution: int, force_fp32: bool = False) -> None:
        super().__init__()
        self.model = model
        self.target_resolution = int(target_resolution)
        self.force_fp32 = bool(force_fp32)

    def forward(self, pixel_values):
        from .model_impl.custom_models import predict_moge_3_depth

        return predict_moge_3_depth(
            self.model,
            pixel_values,
            target_resolution=self.target_resolution,
            apply_mask=True,
            force_fp32=self.force_fp32,
        )


class NativeFlashDepthOnnxExportWrapper(torch.nn.Module):
    rgb_input = True

    def __init__(self, model, *, force_fp32: bool = False) -> None:
        super().__init__()
        self.model = model
        self.force_fp32 = bool(force_fp32)

    def forward(self, pixel_values):
        from .model_impl.custom_models import predict_flashdepth

        return predict_flashdepth(self.model, pixel_values, force_fp32=self.force_fp32)


class VideoDepthAnythingOnnxExportWrapper(torch.nn.Module):
    """Stateless single-frame wrapper for the VDA temporal checkpoint.

    The runtime uses VDA's streaming cache, while an ONNX/MIGraphX graph must
    be deterministic. A singleton temporal dimension is sufficient for the
    first-frame path and keeps the compiled graph free of mutable Python state.
    """

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        sequence = pixel_values.unsqueeze(1)
        features = self.model.forward_features(sequence)
        depth, _ = self.model.forward_depth(features, sequence.shape)
        return depth


def _is_infinidepth_model(model_id: str) -> bool:
    return "infinidepth" in str(model_id).lower()


def _is_video_depth_anything_model(model_id: str) -> bool:
    return "video-depth-anything" in str(model_id).lower()


def _is_da3_model(model_id: str) -> bool:
    return "/da3" in str(model_id).lower() or str(model_id).lower().startswith("da3")


def _da3_preset(model_id: str) -> str:
    model_lower = str(model_id).lower()
    if "nested" in model_lower:
        return "da3nested-giant-large"
    if "metric" in model_lower:
        return "da3metric-large"
    if "mono" in model_lower:
        return "da3mono-large"
    if "giant" in model_lower:
        return "da3-giant"
    if "base" in model_lower:
        return "da3-base"
    if "small" in model_lower:
        return "da3-small"
    return "da3-large"


def _video_depth_anything_encoder(model_id: str) -> str:
    model_lower = str(model_id).lower()
    if "small" in model_lower:
        return "vits"
    if "base" in model_lower:
        return "vitb"
    return "vitl"


def _load_da3_checkpoint(model, model_path, torch) -> None:
    """Load a DA3 checkpoint, including safetensors' shared-module aliases.

    DA3's auxiliary head intentionally reuses one LayerNorm instance across
    its pyramid levels. Safetensors stores that shared parameter once, while a
    strict ``state_dict`` load expects every registered alias. ``load_model``
    understands the sharing metadata and still keeps strict validation for all
    non-aliased parameters.
    """
    if model_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_model

        load_model(model, str(model_path), strict=True)
        return

    checkpoint = torch.load(str(model_path), map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"unsupported DA3 checkpoint format: {model_path}")
    checkpoint = {
        str(key).removeprefix("module."): value
        for key, value in checkpoint.items()
    }
    model.load_state_dict(checkpoint, strict=True)


@contextmanager
def _deterministic_randperm_for_export():
    """Replace unsupported random/quantile ops during nested-model export.

    PyTorch's ONNX exporter has no aten::randperm, aten::randint, or
    aten::quantile lowering. Nested DA3 uses these for deterministic sampling
    and depth/sky alignment. Export-time replacements use ordered samples and
    min/mean/max quantile approximations; original torch functions are restored
    immediately after export.
    """

    original_randperm = torch.randperm
    original_randint = torch.randint
    original_quantile = torch.quantile

    def deterministic_randperm(n, *args, **kwargs):
        kwargs.pop("generator", None)
        kwargs.pop("out", None)
        return torch.arange(n, *args, **kwargs)

    def deterministic_randint(*args, **kwargs):
        size = kwargs.get("size")
        if size is None:
            if len(args) >= 3:
                size = args[2]
            elif len(args) >= 2 and isinstance(args[1], (tuple, list, torch.Size)):
                size = args[1]
        if size is None:
            count = 1
        elif isinstance(size, int):
            count = size
        else:
            count = 1
            for dim in size:
                count *= int(dim)
        dtype = kwargs.get("dtype", torch.long)
        device = kwargs.get("device")
        return torch.arange(count, dtype=dtype, device=device)

    def deterministic_quantile(input_tensor, q, *args, **kwargs):
        kwargs.pop("interpolation", None)
        dim = kwargs.get("dim")
        keepdim = bool(kwargs.get("keepdim", False))
        q_value = float(q.detach().item() if hasattr(q, "detach") else q)
        if q_value >= 0.9:
            return torch.amax(input_tensor, dim=dim, keepdim=keepdim)
        if q_value <= 0.1:
            return torch.amin(input_tensor, dim=dim, keepdim=keepdim)
        return torch.mean(input_tensor, dim=dim, keepdim=keepdim)

    torch.randperm = deterministic_randperm
    torch.randint = deterministic_randint
    torch.quantile = deterministic_quantile
    try:
        yield
    finally:
        torch.randperm = original_randperm
        torch.randint = original_randint
        torch.quantile = original_quantile


@contextmanager
def _quiet_onnx_export_warnings():
    import torch

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        warnings.filterwarnings(
            "ignore",
            message=r"ONNX export mode is set to TrainingMode\.EVAL, but operator 'instance_norm' is set to train=True.*",
            category=UserWarning,
        )
        yield


def export_zipdepth_encoder_onnx(
    model,
    output_path: str | Path,
    *,
    height: int,
    width: int,
) -> Path:
    output_path = Path(output_path)
    parameter = next(model.parameters())
    dummy_input = torch.rand(
        1,
        3,
        int(height),
        int(width),
        device=parameter.device,
        dtype=parameter.dtype,
    )
    wrapper = ZipDepthEncoderOnnxExportWrapper(model).eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with activity_progress(f"Exporting ZipDepth encoder ONNX: {output_path.name}"):
        with torch.no_grad(), _quiet_onnx_export_warnings():
            torch.onnx.export(
                wrapper,
                dummy_input,
                str(output_path),
                input_names=["pixel_values"],
                output_names=[
                    "s_half",
                    "s_quarter",
                    "feature_0",
                    "feature_1",
                    "feature_2",
                    "feature_3",
                ],
                do_constant_folding=True,
                export_params=True,
                verbose=False,
                training=torch.onnx.TrainingMode.EVAL,
                dynamo=False,
            )
    return output_path


def load_model_for_dtype(
    auto_model_cls,
    model_id: str,
    *,
    model_name: str | None = None,
    dtype,
    device,
    cache_dir: Path,
    local_files_only: bool,
    force_download: bool,
    height: int = 294,
    width: int = 518,
):
    import torch

    from .model_registry import ModelRegistry

    try:
        spec = ModelRegistry.default().get(model_name or model_id)
    except KeyError:
        spec = None

    if spec is not None and spec.family == "depth-pro-2":
        from .model_impl.custom_models import load_depth_pro_2

        model, _ = load_depth_pro_2(
            model_name_or_id=spec.name,
            cache_dir=cache_dir,
            device=device,
            dtype=dtype,
            local_files_only=local_files_only,
            force_download=force_download,
        )
        return NativeDepthPro2OnnxExportWrapper(model).eval()

    if spec is not None and spec.family == "moge-3":
        from .model_impl.custom_models import load_moge_3

        model, _ = load_moge_3(
            model_name_or_id=spec.name,
            cache_dir=cache_dir,
            device=device,
            compat_profile=True,
            local_files_only=local_files_only,
            force_download=force_download,
        )
        if hasattr(model, "onnx_compatible_mode"):
            model.onnx_compatible_mode = True
        return NativeMoGeOnnxExportWrapper(
            model,
            target_resolution=max(int(height), int(width)),
            force_fp32=dtype == torch.float32,
        ).eval()

    if spec is not None and spec.family == "flashdepth":
        from .model_impl.custom_models import load_flashdepth

        model, _ = load_flashdepth(
            model_name_or_id=spec.name,
            cache_dir=cache_dir,
            device=device,
            local_files_only=local_files_only,
            force_download=force_download,
        )
        return NativeFlashDepthOnnxExportWrapper(
            model,
            force_fp32=dtype == torch.float32,
        ).eval()

    if "zipdepth" in str(model_id).lower():
        from .depth_provider import ZIPDEPTH_PATCH_SIZE, ZipDepthProvider

        provider = ZipDepthProvider(
            model_id=model_id,
            model_name=model_name or model_id,
            device=device,
            cache_dir=cache_dir,
            dtype=dtype,
            depth_resolution=384,
            patch_size=ZIPDEPTH_PATCH_SIZE,
            local_files_only=local_files_only,
            force_download=force_download,
        )
        return ZipDepthOnnxExportWrapper(provider.load()).to(device=device, dtype=dtype).eval()

    if _is_infinidepth_model(model_id):
        from stereo_runtime.model_impl.InfiniDepth.api import InfiniDepthModel

        from .depth_provider import _infinidepth_encoder_for_model, _resolve_hf_model_file

        model_path = _resolve_hf_model_file(
            model_id,
            cache_dir,
            local_files_only=local_files_only,
            force_download=force_download,
        )
        model = InfiniDepthModel(model_path=model_path, encoder=_infinidepth_encoder_for_model(model_id)).to(device, dtype=dtype)
        model.eval()
        return InfiniDepthOnnxExportWrapper(model, fp32=dtype != torch.float16).eval()

    if _is_da3_model(model_id):
        from stereo_runtime.model_impl.depth_anything_3.api_n import DepthAnything3

        from .model_artifacts import find_local_model_weight
        from .model_registry import resolve_model_dir

        model_dir = resolve_model_dir(model_id, cache_dir)
        model_path = find_local_model_weight(model_dir)
        if model_path is None:
            raise FileNotFoundError(f"DA3 checkpoint not found for {model_id!r} in {model_dir}")
        model = DepthAnything3(model_name=_da3_preset(model_id))
        _load_da3_checkpoint(model, model_path, torch)
        model = model.to(device=device, dtype=dtype).eval()
        if "nested" in str(model_id).casefold():
            model._d2s_nested_export_simple = True
        return DepthOnnxExportWrapper(model).eval()

    if _is_video_depth_anything_model(model_id):
        from stereo_runtime.model_impl.video_depth_anything.vda2_s import VideoDepthAnything

        from .model_artifacts import find_local_model_weight
        from .model_registry import resolve_model_dir

        model_path = find_local_model_weight(resolve_model_dir(model_id, cache_dir))
        if model_path is None:
            raise FileNotFoundError(
                f"Video-Depth-Anything checkpoint not found for {model_id!r} in "
                f"{resolve_model_dir(model_id, cache_dir)}"
            )
        model_configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        }
        encoder = _video_depth_anything_encoder(model_id)
        model = VideoDepthAnything(**model_configs[encoder])
        checkpoint = torch.load(str(model_path), map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if isinstance(checkpoint, dict) and "model" in checkpoint and isinstance(checkpoint["model"], dict):
            checkpoint = checkpoint["model"]
        if not isinstance(checkpoint, dict):
            raise RuntimeError(f"unsupported Video-Depth-Anything checkpoint format: {model_path}")
        checkpoint = {
            str(key).removeprefix("module."): value
            for key, value in checkpoint.items()
        }
        model.load_state_dict(checkpoint, strict=True)
        model = model.to(device=device, dtype=dtype).eval()
        return VideoDepthAnythingOnnxExportWrapper(model).eval()

    from .model_artifacts import find_local_model_snapshot

    local_snapshot = find_local_model_snapshot(model_id, cache_dir)
    model_source = (
        str(local_snapshot)
        if local_snapshot is not None or local_files_only
        else model_id
    )
    if local_snapshot is not None or local_files_only:
        local_files_only = True

    model = auto_model_cls.from_pretrained(
        model_source,
        dtype=dtype,
        cache_dir=str(cache_dir),
        weights_only=True,
        local_files_only=local_files_only,
        force_download=force_download,
    ).to(device)
    if dtype == torch.float16:
        model.half()
    else:
        model.float()
    model.eval()
    return DepthOnnxExportWrapper(model).eval()


def export_depth_model_onnx(
    *,
    model_id: str,
    output_path: str | Path,
    cache_dir: str | Path,
    model_name: str | None = None,
    device: str = "cuda",
    height: int = 294,
    width: int = 518,
    dtype: OnnxDtypeMode = "auto",
    local_files_only: bool = False,
    force_download: bool = True,
    auto_model_cls=None,
    isolate_gpu_crash: bool = True,
) -> OnnxExportResult:
    import torch

    custom_model_cls = auto_model_cls is not None
    if auto_model_cls is None:
        from transformers import AutoModelForDepthEstimation

        auto_model_cls = AutoModelForDepthEstimation

    device_obj = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    # Choose the dtype for the requested device: the exported graph still runs on the GPU.
    dtype_obj, dtype_name, dtype_reason = choose_export_dtype(model_id, device_obj, dtype)
    if isolate_gpu_crash and device_obj.type == "cuda" and not custom_model_cls and _avx512_is_off():
        result, crashed = _export_in_child_process(
            {
                "model_id": model_id,
                "output_path": output_path,
                "cache_dir": cache_dir,
                "model_name": model_name,
                "device": device,
                "height": height,
                "width": width,
                "dtype": dtype,
                "local_files_only": local_files_only,
                "force_download": force_download,
            }
        )
        if result is not None:
            return result
        if crashed:
            device_obj = torch.device("cpu")
            status_write(
                "GPU conversion crashed because AVX-512 is off on this PC. Retrying on the CPU; "
                "this is slower but only happens once per model and size."
            )
        # Any other failure: export here on the GPU so the real error reaches the caller.
    output_path = Path(output_path)
    cache_dir = Path(cache_dir)

    with activity_progress(f"Loading model for ONNX export: {model_id}"):
        model = load_model_for_dtype(
            auto_model_cls,
            model_id,
            model_name=model_name,
            dtype=dtype_obj,
            device=device_obj,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            force_download=force_download,
            height=height,
            width=width,
        )

    with activity_progress(f"Probing ONNX export dtype: {dtype_name}"):
        ok, probe_reason = probe_model_dtype(model, device=device_obj, dtype=dtype_obj, height=height, width=width)
    if dtype in ("auto", "fp16") and not ok and dtype_name == "fp16":
        del model
        if device_obj.type == "cuda":
            torch.cuda.empty_cache()
        dtype_obj = torch.float32
        dtype_name = "fp32"
        dtype_reason = f"{dtype}: fp16 probe failed ({probe_reason}); fallback fp32"
        output_path = output_path.with_name(output_path.name.replace("model_fp16_", "model_fp32_"))
        with activity_progress(f"Reloading model for ONNX export: {dtype_name}"):
            model = load_model_for_dtype(
                auto_model_cls,
                model_id,
                model_name=model_name,
                dtype=dtype_obj,
                device=device_obj,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                force_download=False,
                height=height,
                width=width,
            )
        with activity_progress(f"Probing ONNX export dtype: {dtype_name}"):
            ok, probe_reason = probe_model_dtype(model, device=device_obj, dtype=dtype_obj, height=height, width=width)
    if not ok:
        raise RuntimeError(f"export dtype probe failed for {dtype_name}: {probe_reason}")

    dummy_factory = torch.rand if "zipdepth" in model_id.lower() else torch.randn
    dummy_input = dummy_factory(1, 3, height, width, device=device_obj, dtype=dtype_obj)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_write(
        f"Exporting ONNX: {output_path.name}. This may take a while; "
        "see the progress bar above."
    )
    nested_export_context = (
        _deterministic_randperm_for_export()
        if "nested" in model_id.casefold()
        else nullcontext()
    )
    with (
        activity_progress(f"Exporting ONNX: {output_path.name}"),
        torch.no_grad(),
        _quiet_onnx_export_warnings(),
        nested_export_context,
    ):
        torch.onnx.export(
            model,
            dummy_input,
            str(output_path),
            input_names=["pixel_values"],
            output_names=["predicted_depth"],
            do_constant_folding=True,
            export_params=True,
            verbose=False,
            training=torch.onnx.TrainingMode.EVAL,
            dynamo=False,
        )
    from .onnx_compat import normalize_onnx_transpose_perms, stabilize_onnx_attention_for_migraphx

    normalized_nodes = normalize_onnx_transpose_perms(output_path)
    if normalized_nodes:
        status_write(
            f"Normalized {normalized_nodes} ONNX negative Transpose "
            "permutation(s) for MIGraphX compatibility."
        )
    model_key = f"{model_id} {model_name or ''}".casefold()
    attention_risk = "depthpro2" in model_key or any(
        token in model_key for token in ("moge3-g", "moge-3-g", "moge-3-vitg")
    )
    if attention_risk:
        stabilized_blocks = stabilize_onnx_attention_for_migraphx(output_path)
        if stabilized_blocks:
            status_write(
                f"Stabilized {stabilized_blocks} attention block(s) in FP32 "
                "to avoid all-zero/NaN output from accelerated backends."
            )
    status_write(f"ONNX export complete: {output_path.name}.")

    return OnnxExportResult(
        output_path=output_path,
        dtype_name=dtype_name,
        dtype_reason=dtype_reason,
        probe_reason=probe_reason,
        size_mb=output_path.stat().st_size / (1024 * 1024),
    )
