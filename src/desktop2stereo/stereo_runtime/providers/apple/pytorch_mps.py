from __future__ import annotations

import contextlib
import os
import sys
import threading
import types
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from stereo_runtime.depth_provider import (
    DISTILL_ANY_DEPTH_BASE_MODEL_ID,
    DISTILL_ANY_DEPTH_BASE_RESOLUTION,
    DISTILL_ANY_DEPTH_PATCH_SIZE,
    DepthProfileResult,
    DepthProviderInfo,
    DistillAnyDepthBase518,
    GenericAutoDepthProvider,
    _model_output_semantics,
    ZipDepthProvider,
)
from stereo_runtime.depth_upsample import DepthUpsampleMode

from .coreml_export_compat import export_copy, fixed_shape_export


def is_mps_torch_available() -> bool:
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


class _MpsInfoMixin:
    def _mark_mps_info(self, info: DepthProviderInfo) -> DepthProviderInfo:
        return replace(
            info,
            depth_backend="pytorch_mps",
            runtime="transformers-mps",
            execution_provider="Apple MPS PyTorch",
            fallback_reason=None if is_mps_torch_available() else "torch.backends.mps is not available",
            output_device=str(self.device),
        )


def coreml_availability_error() -> str | None:
    """Return an actionable Core ML setup error, or ``None`` when available."""
    if sys.platform != "darwin":
        return "Core ML acceleration requires macOS"
    try:
        import coremltools  # noqa: F401
    except Exception as exc:
        return (
            f"CoreML import failed ({type(exc).__name__}: {exc}); "
            "run src/env_install/install-mps to repair the macOS environment"
        )
    return None


def is_coreml_available() -> bool:
    """CoreML acceleration is macOS-only and needs coremltools."""
    return coreml_availability_error() is None


@contextlib.contextmanager
def coreml_safe_interpolate():
    """Swap bicubic resampling to bilinear during TorchScript tracing.

    CoreML cannot represent bicubic interpolation; the patch only applies
    inside this block.
    """
    orig_interpolate = torch.nn.functional.interpolate

    def patched_interpolate(
        input,
        size=None,
        scale_factor=None,
        mode="nearest",
        align_corners=None,
        recompute_scale_factor=None,
        antialias=False,
    ):
        if mode == "bicubic":
            mode = "bilinear"
        return orig_interpolate(
            input,
            size=size,
            scale_factor=scale_factor,
            mode=mode,
            align_corners=align_corners,
            recompute_scale_factor=recompute_scale_factor,
            antialias=antialias,
        )

    torch.nn.functional.interpolate = patched_interpolate
    try:
        yield
    finally:
        torch.nn.functional.interpolate = orig_interpolate


class ModelForCoreML(torch.nn.Module):
    """Return a single depth tensor so TorchScript tracing stays simple."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        if hasattr(self.model, "predict_depth"):
            out = self.model.predict_depth(x)
            if isinstance(out, torch.Tensor):
                return out
            raise RuntimeError("Unsupported predict_depth return type for CoreML export")
        try:
            out = self.model(pixel_values=x)
        except TypeError:
            out = self.model(x)
        if isinstance(out, torch.Tensor):
            return out
        if hasattr(out, "predicted_depth"):
            return out.predicted_depth
        if isinstance(out, dict):
            if "predicted_depth" in out:
                return out["predicted_depth"]
            for value in out.values():
                if isinstance(value, torch.Tensor):
                    return value
        if isinstance(out, (tuple, list)):
            if len(out) > 0 and isinstance(out[0], torch.Tensor):
                return out[0]
        raise RuntimeError("Unsupported model output type for CoreML export")


class CoreMLEngine:
    """Callable stand-in for the torch depth model.

    Returns an object exposing ``predicted_depth`` (on the provider device) so
    both provider base classes run their normal postprocessing unchanged.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str | torch.device,
        *,
        compute_units_choice: str | None = None,
    ) -> None:
        self._model_path = str(model_path)
        self._model = None
        self._model_lock = threading.Lock()
        self._compute_units_choice = (
            compute_units_choice
            or os.environ.get("D2S_COREML_COMPUTE_UNITS", "all")
        ).strip().lower()
        self.device = torch.device(device)
        self.native_io = None
        self.native_io_reason = "not_attempted"

    @property
    def model(self):
        # The native bridge owns its MLModel. Load a second model only when a
        # caller actually needs Python prediction (including native fallback).
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                self._model = self._load_python_model()
        return self._model

    @model.setter
    def model(self, value):
        self._model = value

    def _load_python_model(self):
        import coremltools as ct

        # ComputeUnit.ALL lets CoreML schedule depth on the GPU, whose Metal
        # work then serializes with the MPS synthesis stream ACROSS frames
        # (frame N's host pull drains frame N-1's CoreML-GPU tail). Pinning
        # to ANE(+CPU) frees the GPU for torch MPS entirely.
        # D2S_COREML_COMPUTE_UNITS: all (default) | ane | cpu_and_gpu
        units = {
            "ane": getattr(ct.ComputeUnit, "CPU_AND_NE", ct.ComputeUnit.ALL),
            "gpu": ct.ComputeUnit.CPU_AND_GPU,
            "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
            "cpu": ct.ComputeUnit.CPU_ONLY,
        }.get(self._compute_units_choice, ct.ComputeUnit.ALL)
        return ct.models.MLModel(
            self._model_path,
            compute_units=units,
        )

    def enable_native_io(
        self,
        model_path: str | Path,
        input_width: int,
        input_height: int,
        *,
        normalization: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
        compute_units: str | None = None,
        temporal_history_weight: float = 0.0,
        temporal_change_threshold: float = 0.1,
    ) -> None:
        """Try native shared-buffer IO without changing Python CoreML fallback."""
        if sys.platform != "darwin" or os.environ.get(
            "D2S_COREML_NATIVE_IO", "1"
        ).strip().lower() in {"0", "false", "off"}:
            self.native_io_reason = "disabled"
            return
        try:
            from .native import NativeCoreMLIOBridge

            bridge, reason = NativeCoreMLIOBridge.try_create(
                model_path,
                int(input_width),
                int(input_height),
                normalization=normalization,
                compute_units=compute_units or self._compute_units_choice,
                temporal_history_weight=temporal_history_weight,
                temporal_change_threshold=temporal_change_threshold,
            )
            self.native_io = bridge
            self.native_io_reason = reason or "active"
        except Exception as exc:
            self.native_io = None
            self.native_io_reason = f"{type(exc).__name__}: {exc}"

    def predict_native(self, pixel_buffer: Any, frame_id: int):
        bridge = getattr(self, "native_io", None)
        if bridge is None:
            return None
        return bridge.predict(pixel_buffer, int(frame_id))

    def close(self) -> None:
        bridge = getattr(self, "native_io", None)
        if bridge is not None:
            bridge.close()
        self.native_io = None

    def __call__(self, pixel_values: torch.Tensor):
        import numpy as np

        # Skip the detach/cpu round trip when the caller already hands us a
        # contiguous CPU float32 tensor (from_numpy/numpy share memory).
        if (
            isinstance(pixel_values, torch.Tensor)
            and pixel_values.device.type == "cpu"
            and pixel_values.dtype == torch.float32
            and pixel_values.is_contiguous()
        ):
            np_input = pixel_values.numpy()
        else:
            np_input = pixel_values.detach().cpu().numpy()
        # Core ML is invoked from the long-lived stereo pipeline thread. PyObjC
        # otherwise leaves autoreleased Objective-C objects pending on that
        # thread; high-rate media playback eventually tears down one of those
        # objects while Python still holds the prediction buffer.
        try:
            import objc
        except Exception:
            autorelease_pool = contextlib.nullcontext
        else:
            autorelease_pool = objc.autorelease_pool
        with autorelease_pool():
            out = self.model.predict({"pixel_values": np_input})
        value = next(iter(out.values())) if isinstance(out, dict) else out
        # from_numpy wraps the prediction buffer without a copy; only pay the
        # device transfer when postprocessing actually runs off-CPU.
        tensor = torch.from_numpy(np.ascontiguousarray(value))
        nonfinite_count = 0
        if self.device.type != "cpu":
            if tensor.is_floating_point():
                nonfinite_count = int((~torch.isfinite(tensor)).sum().item())
            # CoreML returns a host tensor. The media path can immediately
            # release and reuse the NumPy/CPU output buffer on the next frame.
            # MPS does not retain that host storage for an asynchronous copy,
            # so the transfer must complete before this local tensor dies.
            # This is also required for the P010 video path, which can submit
            # frames much faster than the CoreML/ANE result is consumed.
            tensor = tensor.to(
                self.device,
                non_blocking=self.device.type not in {"mps", "cpu"},
            )
        if tensor.is_floating_point():
            # fp16/fp32 engines can emit NaN/Inf on pathological inputs
            # (denormal overflow, 0/0 in attention). Sanitize here so depth
            # normalization downstream never sees non-finite values; far
            # plane (1.0) is the conservative fallback for a poisoned pixel.
            tensor = torch.nan_to_num(tensor, nan=1.0, posinf=1.0, neginf=0.0)
        return SimpleNamespace(
            predicted_depth=tensor,
            finite_depth=True,
            nonfinite_count=nonfinite_count,
        )


def _safe_model_tag(model_id: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in str(model_id)).strip("-")


def install_coremltools_workarounds() -> bool:
    """Patch coremltools' aten::int lowering for torch >= 2.8 traces.

    Newer tracers feed length-1 constant arrays into ``aten::int``; stock
    coremltools calls ``int(x.val)`` on the array and crashes with
    "only 0-dimensional arrays can be converted to Python scalars".
    Idempotent and limited to this process.
    """
    try:
        import numpy as np
        from coremltools.converters.mil.frontend.torch import torch_op_registry as treg
        from coremltools.converters.mil.frontend.torch import ops as tops
        from coremltools.converters.mil import Builder as mb
    except Exception:
        return False

    if getattr(tops, "_d2s_int_cast_patched", False):
        return True

    def _safe_int_cast(context, node):
        inputs = tops._get_inputs(context, node, expected=1)
        x = inputs[0]
        if not (len(x.shape) == 0 or all(d == 1 for d in x.shape)):
            raise ValueError("input to cast must be either a scalar or a length 1 tensor")
        if x.can_be_folded_to_const():
            values = np.asarray(x.val).ravel()
            value = int(values[0]) if values.size else 0
            res = mb.const(val=value, name=node.name)
        elif len(x.shape) > 0:
            squeezed = mb.squeeze(x=x, name=node.name + "_item")
            res = mb.cast(x=squeezed, dtype="int32", name=node.name)
        else:
            res = mb.cast(x=x, dtype="int32", name=node.name)
        context.add(res, node.name)

    registry = getattr(treg, "_TORCH_OPS_REGISTRY", None)
    mapping = getattr(registry, "name_to_func_mapping", None)
    if mapping is not None:
        mapping["int"] = _safe_int_cast
    else:
        treg["int"] = _safe_int_cast
    tops._d2s_int_cast_patched = True
    return True


@contextlib.contextmanager
def coreml_safe_dinov2_positions(model):
    """Use pure-Python ints for DINOv2 positional-embedding reshapes.

    transformers builds the sqrt(num_positions) dims with ``torch_int()``,
    which emits tensor-typed reshape sizes that trip coremltools on newer
    torch versions.
    """
    patched = []
    try:
        backbone = getattr(model, "backbone", None)
        emb = getattr(backbone, "embeddings", None)
        if emb is not None and hasattr(emb, "position_embeddings"):

            def static_interpolate_pos_encoding(self, embeddings, height, width):
                num_positions = self.position_embeddings.shape[1] - 1
                if (
                    not torch.jit.is_tracing()
                    and embeddings.shape[1] - 1 == num_positions
                    and height == width
                ):
                    return self.position_embeddings
                class_pos_embed = self.position_embeddings[:, :1]
                patch_pos_embed = self.position_embeddings[:, 1:]
                dim = embeddings.shape[-1]
                new_height = height // self.patch_size
                new_width = width // self.patch_size
                sqrt_num_positions = int(num_positions**0.5)
                patch_pos_embed = patch_pos_embed.reshape(
                    1, sqrt_num_positions, sqrt_num_positions, dim
                ).permute(0, 3, 1, 2)
                target_dtype = patch_pos_embed.dtype
                patch_pos_embed = torch.nn.functional.interpolate(
                    patch_pos_embed.to(torch.float32),
                    size=(new_height, new_width),
                    mode="bilinear",
                    align_corners=False,
                ).to(dtype=target_dtype)
                patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
                return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

            original = getattr(emb, "_d2s_original_interpolate", None)
            if original is None:
                original = emb.interpolate_pos_encoding
                emb._d2s_original_interpolate = original
            if isinstance(emb.interpolate_pos_encoding, types.MethodType) and getattr(
                emb.interpolate_pos_encoding.__func__, "_d2s_static", False
            ):
                pass
            else:
                static_interpolate_pos_encoding._d2s_static = True
                emb.interpolate_pos_encoding = types.MethodType(
                    static_interpolate_pos_encoding, emb
                )
            patched.append(emb)
        yield
    finally:
        for emb in patched:
            original = getattr(emb, "_d2s_original_interpolate", None)
            if original is not None:
                emb.interpolate_pos_encoding = original


class _CoreMLMixin:
    """Lazily convert/load fixed-shape CoreML engines on Apple Silicon."""

    use_coreml: bool = False
    recompile_coreml: bool = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import threading

        self._coreml_engine_lock = threading.Lock()

    @property
    def pipeline_slot_count(self) -> int:
        # MLModel.predict is documented thread-safe; depth fast path has no
        # temporal cross-frame state, so two slots can overlap safely.
        return 2 if self._coreml_enabled() else 1

    def _input_normalization(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        from stereo_runtime.depth_provider import _normalization_tensors_for_model

        return _normalization_tensors_for_model(self.model_id, device, torch.float32)

    def _coreml_compute_units(self) -> str:
        return os.environ.get("D2S_COREML_COMPUTE_UNITS", "all").strip().lower()

    def _coreml_export_usable(self, model_path, inputs, compute_units: str) -> bool:
        """Hook for models whose Core ML export must be proven against PyTorch."""
        return True

    def _coreml_enabled(self) -> bool:
        return bool(getattr(self, "use_coreml", False)) and sys.platform == "darwin"

    def load(self):
        """Keep cached CoreML startup independent from the Transformers stack.

        ``AutoDepthProvider`` calls ``load`` while selecting a provider.  The
        CoreML engine is fixed-shape and is created lazily from the first frame,
        so loading the PyTorch model here is both unnecessary and makes a
        cached CoreML run depend on the optional Transformers import path.
        """
        if self._coreml_enabled():
            return None
        return super().load()

    def _load_torch_model_for_coreml(self):
        """Load the torch model only for CoreML conversion or fallback."""
        return super().load()

    def _run_torch_model_for_coreml(self, tensor: torch.Tensor):
        """Run the normal MPS model after an optional CoreML fallback."""
        model = self._load_torch_model_for_coreml()
        use_autocast = self.device.type == "cuda" and self.dtype == torch.float16
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type, enabled=use_autocast
        ):
            if isinstance(self, ZipDepthProvider):
                return model(tensor)
            return model(pixel_values=tensor)

    def _set_coreml_info(self, *, fallback_reason: str | None = None) -> None:
        self.info = replace(
            self.info,
            depth_backend="coreml" if fallback_reason is None else "pytorch_mps",
            runtime="coreml" if fallback_reason is None else "transformers-mps",
            execution_provider=(
                "Apple Core ML" if fallback_reason is None else "Apple MPS PyTorch"
            ),
            fallback_reason=fallback_reason,
        )

    def _predict_profile_coreml(
        self,
        rgb: torch.Tensor,
        cpu_rgb: torch.Tensor | None = None,
        raw_bgr: torch.Tensor | None = None,
    ):
        from stereo_runtime.depth_provider import (
            _model_input_size_for_model,
            _postprocess_generic_depth,
        )
        from stereo_runtime.depth_upsample import _upsample_depth_canonical
        from stereo_runtime.output import ensure_bchw
        import torch.nn.functional as F

        rgb = ensure_bchw(rgb, name="rgb").to(self.device)
        if rgb.dtype != torch.float32:
            rgb = rgb.float()
        rgb = torch.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
        _, _, height, width = rgb.shape
        resolution = int(
            getattr(self, "depth_resolution", None)
            or DISTILL_ANY_DEPTH_BASE_RESOLUTION
        )
        patch_size = int(getattr(self, "patch_size", None) or 14)
        input_h, input_w = _model_input_size_for_model(
            height, width, resolution, patch_size, self.model_id
        )

        start = time.perf_counter()
        if raw_bgr is not None:
            if raw_bgr.device.type != "cpu":
                raise ValueError("CoreML raw capture staging must remain on CPU")
            if raw_bgr.ndim != 3 or raw_bgr.shape[-1] not in (3, 4):
                raise ValueError(
                    f"CoreML raw capture must be HWC BGR/BGRA, got {tuple(raw_bgr.shape)}"
                )
            # Resize the host capture directly with the same linear filter
            # used by the previous torch path. The result is model-sized, so
            # this avoids a second full-resolution CPU tensor and its costly
            # torch interpolation pass.
            import cv2

            raw_np = raw_bgr.detach().numpy()
            resized = cv2.resize(
                raw_np,
                (int(input_w), int(input_h)),
                interpolation=cv2.INTER_LINEAR,
            )
            if resized.shape[-1] == 4:
                resized = cv2.cvtColor(resized, cv2.COLOR_BGRA2RGB)
            else:
                resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            cpu_rgb = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
            cpu_rgb = cpu_rgb.float().mul_(1.0 / 255.0)
        elif cpu_rgb is not None:
            cpu_rgb = ensure_bchw(cpu_rgb, name="cpu_rgb").float().clamp(0, 1)
        else:
            raise ValueError("CoreML requires raw host capture or CPU RGB staging")
        cpu_rgb = torch.nan_to_num(cpu_rgb, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
        if tuple(cpu_rgb.shape[-2:]) == (input_h, input_w):
            tensor = cpu_rgb.contiguous()
        else:
            tensor = F.interpolate(
                cpu_rgb,
                size=(input_h, input_w),
                mode="bilinear",
                align_corners=False,
                antialias=False,
            )
        mean, std = self._input_normalization(torch.device("cpu"))
        tensor = (tensor - mean) / std
        preprocess_ms = (time.perf_counter() - start) * 1000.0

        engine = self._coreml_engine_for_frame(rgb)
        if engine is None:
            return super().predict_profile(rgb)
        start = time.perf_counter()
        with torch.inference_mode():
            predicted = engine(pixel_values=tensor).predicted_depth
        model_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        depth = _postprocess_generic_depth(predicted, self.model_id)
        depth = _upsample_depth_canonical(
            depth,
            height,
            width,
            rgb=rgb,
            mode=self.depth_upsample,
            edge_strength=self.depth_upsample_edge_strength,
        )
        # CoreML returns a host prediction, then the canonical depth
        # postprocess/upsample runs on MPS. Drain that queue before the source
        # media frame and CoreML output buffers can be reused for the next tick.
        if self.device.type == "mps":
            torch.mps.synchronize()
        postprocess_ms = (time.perf_counter() - start) * 1000.0
        return DepthProfileResult(
            depth,
            preprocess_ms,
            model_ms,
            postprocess_ms,
            finite_depth=True,
            nonfinite_count=int(getattr(predicted, "nonfinite_count", 0)),
            raw_output_semantics=_model_output_semantics(self.model_id),
        )

    def predict_profile(self, rgb: torch.Tensor):
        if self._coreml_enabled():
            cpu_rgb = getattr(rgb, "_d2s_coreml_cpu_rgb", None)
            raw_bgr = getattr(rgb, "_d2s_coreml_raw_bgr", None)
            if isinstance(raw_bgr, torch.Tensor) and raw_bgr.device.type == "cpu":
                return self._predict_profile_coreml(rgb, raw_bgr=raw_bgr)
            if isinstance(cpu_rgb, torch.Tensor) and cpu_rgb.device.type == "cpu":
                return self._predict_profile_coreml(rgb, cpu_rgb)
            result = super().predict_profile(rgb)
            if self.device.type == "mps":
                torch.mps.synchronize()
            return result
        return super().predict_profile(rgb)

    def predict_profile_native(
        self, rgb: torch.Tensor, pixel_buffer: Any, frame_id: int
    ) -> DepthProfileResult | None:
        """Run Core ML from an IOSurface-backed capture without host pixels."""
        if not self._coreml_enabled() or pixel_buffer is None:
            if not getattr(self, "_native_io_skip_logged", False):
                self._native_io_skip_logged = True
                print(
                    "[CoreMLNativeIO] native prediction skipped: "
                    f"coreml={self._coreml_enabled()} pixel_buffer={pixel_buffer is not None}",
                    flush=True,
                )
            return None
        engine = self._coreml_engine_for_frame(rgb)
        native_frame = engine.predict_native(pixel_buffer, int(frame_id))
        if native_frame is None:
            return None
        self.info = replace(
            self.info,
            native_io_binding=bool(native_frame.input_shared),
            native_output_backing=bool(native_frame.output_backing_used),
            native_io_reason="active",
        )
        return DepthProfileResult(
            depth=native_frame,
            preprocess_ms=float(native_frame.preprocess_ms),
            model_ms=float(native_frame.model_ms),
            postprocess_ms=float(native_frame.postprocess_ms),
            finite_depth=bool(native_frame.finite_depth),
            nonfinite_count=int(native_frame.nonfinite_count),
            raw_output_semantics=_model_output_semantics(self.model_id),
            native_depth=native_frame,
            native_resource_handle=native_frame,
            native_zero_copy=bool(native_frame.output_zero_copy),
        )

    def native_io_ready_for_frame(self, width: int, height: int) -> bool:
        """Preflight the native engine without materializing capture pixels."""
        if not self._coreml_enabled():
            return False
        try:
            shape = (1, 3, int(height), int(width))
            probe = torch.empty(shape, device="meta", dtype=torch.float32)
            engine = self._coreml_engine_for_frame(probe)
            return engine is not None and engine.native_io is not None
        except Exception as exc:
            self.native_io_reason = f"{type(exc).__name__}: {exc}"
            return False

    def close(self) -> None:
        engines = getattr(self, "_coreml_engines", None)
        if engines:
            for engine in tuple(engines.values()):
                close = getattr(engine, "close", None)
                if callable(close):
                    close()
            engines.clear()
        parent_close = getattr(super(), "close", None)
        if callable(parent_close):
            parent_close()

    def _coreml_engine_for_frame(
        self, rgb: torch.Tensor, *, model_input: bool = False
    ):
        from stereo_runtime.depth_provider import (
            DISTILL_ANY_DEPTH_BASE_RESOLUTION,
            _model_input_size_for_model,
            ensure_bchw,
        )

        rgb = ensure_bchw(rgb, name="rgb")
        _, _, height, width = rgb.shape
        resolution = int(
            getattr(self, "depth_resolution", None) or DISTILL_ANY_DEPTH_BASE_RESOLUTION
        )
        patch_size = int(getattr(self, "patch_size", None) or 14)
        if model_input:
            input_h, input_w = height, width
        else:
            input_h, input_w = _model_input_size_for_model(
                height, width, resolution, patch_size, self.model_id
            )

        engines = getattr(self, "_coreml_engines", None)
        if engines is None:
            engines = {}
            self._coreml_engines = engines
        key = (int(input_h), int(input_w))
        if key in engines:
            return engines[key]

        # Parallel depth slots may race the one-time conversion; hold a lock
        # for the create path and re-check the cache inside it.
        with getattr(self, "_coreml_engine_lock", contextlib.nullcontext()):
            if key in engines:
                return engines[key]
            return self._coreml_engine_create_locked(
                key,
                engines,
                calibration_rgb=rgb,
                model_input=model_input,
            )

    def _export_coreml(self, ct, torch_model, path: Path, input_h: int, input_w: int) -> None:
        """Trace ``torch_model`` and save it as a Float16 ML Program."""
        install_coremltools_workarounds()
        wrapped = ModelForCoreML(torch_model).float().eval()
        # Trace on the same device as the model weights; the converted
        # mlpackage is device-independent.
        trace_device = next(torch_model.parameters()).device
        dummy_factory = torch.rand if "zipdepth" in self.model_id.lower() else torch.randn
        dummy = dummy_factory(1, 3, input_h, input_w, device=trace_device, dtype=torch.float32)
        with torch.no_grad(), coreml_safe_interpolate(), coreml_safe_dinov2_positions(
            torch_model
        ):
            traced = torch.jit.trace(wrapped, dummy, strict=False)
            traced = torch.jit.freeze(traced)
        mlmodel = ct.convert(
            traced,
            inputs=[
                ct.TensorType(
                    name="pixel_values",
                    shape=dummy.shape,
                    dtype=__import__("numpy").float32,
                )
            ],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.ALL,
            minimum_deployment_target=ct.target.macOS13,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        mlmodel.save(str(path))

    def _run_coreml_source(self, torch_model, sample: dict) -> object:
        """Depth from the PyTorch source model, the reference for Core ML exports."""
        parameter = next(torch_model.parameters())
        pixels = torch.from_numpy(sample["pixel_values"]).to(parameter.device, parameter.dtype)
        with torch.no_grad(), coreml_safe_dinov2_positions(torch_model):
            return ModelForCoreML(torch_model)(pixels).float().cpu().numpy()

    def _coreml_engine_create_locked(
        self,
        key,
        engines,
        *,
        calibration_rgb: torch.Tensor | None = None,
        model_input: bool = False,
    ):
        # ``key`` is the (input_h, input_w) engine-size tuple computed by
        # _coreml_engine_for_frame; those names were previously referenced
        # here without being defined, raising NameError on EVERY frame and
        # silently knocking depth back to plain PyTorch MPS.
        input_h, input_w = int(key[0]), int(key[1])
        dtype_tag = "fp16" if self.dtype == torch.float16 else "fp32"
        model_tag = self.model_name if "zipdepth" in self.model_id.lower() else self.model_id
        model_dir = Path(str(self.cache_dir)) / "coreml" / _safe_model_tag(model_tag)
        model_path = model_dir / f"model_{dtype_tag}_{input_h}x{input_w}.mlpackage"

        engine = None
        try:
            import coremltools as ct
        except Exception as exc:
            self._set_coreml_info(fallback_reason="coremltools_unavailable")
            print(
                f"[CoreML] {coreml_availability_error() or exc}; using PyTorch MPS",
                flush=True,
            )
            engines[key] = None
            return None

        if not model_path.exists() or self.recompile_coreml:
            print(
                f"[CoreML] Compiling {model_path.name} "
                "(this may take a while on first run)...",
                flush=True,
            )
            try:
                self._export_coreml(
                    ct, self._load_torch_model_for_coreml(), model_path, input_h, input_w
                )
                print(f"[CoreML] Model saved to {model_path}", flush=True)
            except Exception as exc:
                self._set_coreml_info(
                    fallback_reason=f"coreml_compile_failed:{type(exc).__name__}"
                )
                print(f"[CoreML] conversion failed ({exc}); using PyTorch MPS", flush=True)
                engines[key] = None
                return None
        else:
            print(f"[CoreML] Using cached model {model_path.name}", flush=True)

        active_model_path = model_path
        quantization = None
        compute_units = self._coreml_compute_units()
        try:
            calibration_inputs = None
            if (
                calibration_rgb is not None
                and calibration_rgb.device.type != "meta"
            ):
                tensor = calibration_rgb.to(self.device).float()
                if tuple(tensor.shape[-2:]) != (input_h, input_w):
                    tensor = torch.nn.functional.interpolate(
                        tensor,
                        size=(input_h, input_w),
                        mode="bilinear",
                        align_corners=False,
                        antialias=False,
                    )
                if not model_input:
                    mean, std = self._input_normalization(self.device)
                    tensor = (tensor - mean) / std
                if self.device.type == "mps":
                    torch.mps.synchronize()
                pixel_values = tensor.detach().float().cpu().numpy()
                temporal_probe = pixel_values.copy()
                temporal_probe[:, :, 1:, :] += 0.01
                calibration_inputs = [
                    {"pixel_values": pixel_values},
                    {"pixel_values": temporal_probe},
                ]
            if calibration_inputs is None:
                from .coreml_quantization import deterministic_coreml_inputs

                calibration_inputs = deterministic_coreml_inputs(
                    "pixel_values",
                    (1, 3, int(input_h), int(input_w)),
                )
            if not self._coreml_export_usable(model_path, calibration_inputs, compute_units):
                self._set_coreml_info(fallback_reason="coreml_output_rejected")
                engines[key] = None
                return None

            from .coreml_ane import select_ane_layout
            from .coreml_quantization import (
                quantization_profiles_for_mode,
                select_quantized_coreml_model,
            )

            try:
                model_path = active_model_path = select_ane_layout(
                    model_path,
                    load_model=self._load_torch_model_for_coreml,
                    export=lambda model, path: self._export_coreml(ct, model, path, input_h, input_w),
                    run_source=self._run_coreml_source,
                    inputs=calibration_inputs,
                    compute_units=compute_units,
                    recompile=self.recompile_coreml,
                )
            except Exception as exc:  # noqa: BLE001 - the layout is an optional speedup
                print(
                    f"[CoreML] Neural Engine layout skipped: {type(exc).__name__}: {exc}",
                    flush=True,
                )

            quantization_profiles = quantization_profiles_for_mode(
                getattr(self, "coreml_quantization", "auto")
            )
            if quantization_profiles == ():
                # Explicit Off: keep the native float compile path regardless
                # of D2S_COREML_QUANTIZATION.
                print("[CoreML] quantization disabled", flush=True)
            else:
                quantization = select_quantized_coreml_model(
                    model_path,
                    inputs=calibration_inputs,
                    compute_unit=compute_units,
                    target_fps=max(
                        0.0,
                        float(os.environ.get("D2S_COREML_QUANT_TARGET_FPS", "30") or 30),
                    ),
                    force=self.recompile_coreml,
                    # Explicit modes win over D2S_COREML_QUANT_PROFILES; None
                    # keeps the environment/default candidate order (Auto).
                    profiles=quantization_profiles or None,
                )
            if quantization is not None:
                active_model_path = Path(quantization.package_path)
        except Exception as exc:  # noqa: BLE001 - quantized weights are optional
            print(
                f"[CoreML] quantization skipped: {type(exc).__name__}: {exc}",
                flush=True,
            )

        print("[CoreML] Loading inference runtime and Metal pipelines...", flush=True)
        engine = CoreMLEngine(active_model_path, self.device, compute_units_choice=compute_units)
        mean, std = self._input_normalization(torch.device("cpu"))
        engine.enable_native_io(
            active_model_path,
            input_w,
            input_h,
            normalization=(tuple(mean.flatten().tolist()), tuple(std.flatten().tolist())),
            compute_units=compute_units,
            temporal_history_weight=(
                quantization.temporal_history_weight
                if quantization is not None
                else 0.0
            ),
            temporal_change_threshold=(
                quantization.temporal_change_threshold
                if quantization is not None
                else 0.1
            ),
        )
        if engine.native_io is None:
            _ = engine.model  # Finish fallback loading before announcing Ready.
        self._set_coreml_info()
        self.info = replace(
            self.info,
            native_io_binding=engine.native_io is not None,
            native_io_reason=engine.native_io_reason,
            coreml_artifact_path=str(active_model_path),
            coreml_quantization_profile=(
                quantization.profile if quantization is not None else None
            ),
            temporal_change_threshold=(
                quantization.temporal_change_threshold
                if quantization is not None
                else 0.1
            ),
            coreml_quantization_metrics=(
                {
                    **quantization.__dict__,
                    "latency_ratio": quantization.latency_ratio,
                    "speedup": quantization.speedup,
                }
                if quantization is not None
                else None
            ),
        )
        units_label = compute_units
        native_label = (
            "native_io=active"
            if engine.native_io is not None
            else f"native_io=fallback:{engine.native_io_reason}"
        )
        print(
            f"[CoreML] Ready (compute units: {units_label}; {native_label})",
            flush=True,
        )
        engines[key] = engine
        return engine

    def _run_depth_model(self, tensor: torch.Tensor):
        # Route only the model call through CoreML; base pre/post stays.
        # No shared-state mutation (the old self._model swap raced under
        # parallel depth slots).
        if not self._coreml_enabled():
            return super()._run_depth_model(tensor)
        engine = self._coreml_engine_for_frame(tensor, model_input=True)
        if engine is None:
            return self._run_torch_model_for_coreml(tensor)
        with torch.inference_mode():
            return engine(pixel_values=tensor)


class DistillAnyDepthBaseMps(_CoreMLMixin, _MpsInfoMixin, DistillAnyDepthBase518):
    def __init__(
        self,
        *,
        device: str | torch.device = "mps",
        cache_dir: str | Path | None = None,
        dtype: torch.dtype | None = None,
        local_files_only: bool = False,
        force_download: bool = False,
        depth_resolution: int = DISTILL_ANY_DEPTH_BASE_RESOLUTION,
        patch_size: int | None = DISTILL_ANY_DEPTH_PATCH_SIZE,
        depth_upsample: DepthUpsampleMode = "bilinear",
        depth_upsample_edge_strength: float = 0.35,
        use_coreml: bool = False,
        recompile_coreml: bool = False,
        coreml_quantization: str = "auto",
    ) -> None:
        super().__init__(
            device=device,
            cache_dir=cache_dir,
            dtype=dtype,
            local_files_only=local_files_only,
            force_download=force_download,
            depth_upsample=depth_upsample,
            depth_upsample_edge_strength=depth_upsample_edge_strength,
        )
        self.model_id = DISTILL_ANY_DEPTH_BASE_MODEL_ID
        self.depth_resolution = int(depth_resolution)
        self.patch_size = patch_size
        self.use_coreml = bool(use_coreml)
        self.recompile_coreml = bool(recompile_coreml)
        self.coreml_quantization = str(coreml_quantization).strip().casefold()
        self.info = self._mark_mps_info(self.info)


class GenericAutoDepthMpsProvider(_CoreMLMixin, _MpsInfoMixin, GenericAutoDepthProvider):
    def __init__(
        self,
        *,
        model_id: str,
        model_name: str | None = None,
        device: str | torch.device = "mps",
        cache_dir: str | Path | None = None,
        dtype: torch.dtype | None = None,
        depth_resolution: int = 518,
        patch_size: int | None = 14,
        local_files_only: bool = False,
        force_download: bool = False,
        depth_upsample: DepthUpsampleMode = "bilinear",
        depth_upsample_edge_strength: float = 0.35,
        use_coreml: bool = False,
        recompile_coreml: bool = False,
        coreml_quantization: str = "auto",
    ) -> None:
        super().__init__(
            model_id=model_id,
            model_name=model_name,
            device=device,
            cache_dir=cache_dir,
            dtype=dtype,
            depth_resolution=depth_resolution,
            patch_size=patch_size,
            local_files_only=local_files_only,
            force_download=force_download,
            depth_upsample=depth_upsample,
            depth_upsample_edge_strength=depth_upsample_edge_strength,
        )
        self.use_coreml = bool(use_coreml)
        self.recompile_coreml = bool(recompile_coreml)
        self.coreml_quantization = str(coreml_quantization).strip().casefold()
        self.info = self._mark_mps_info(self.info)


def uses_export_loader(model_id: str) -> bool:
    """Checkpoints Transformers cannot read; the ONNX exporter's loaders can."""
    lowered = str(model_id).lower()
    return any(token in lowered for token in ("/da3", "video-depth-anything", "infinidepth"))


class ExportWrapperDepthProvider(GenericAutoDepthProvider):
    """DA3, Video-Depth-Anything and InfiniDepth as ``pixel_values -> depth`` modules.

    Video-Depth-Anything runs one frame at a time, as in the compiled backends.
    """

    def load(self):
        if self._model is not None:
            return self._model
        from stereo_runtime.model_artifacts import ensure_model_downloaded
        from stereo_runtime.model_registry import ModelRegistry
        from stereo_runtime.onnx_export import load_model_for_dtype

        try:
            ensure_model_downloaded(
                ModelRegistry.default().get(self.model_id),
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                force_download=self.force_download,
            )
        except KeyError:
            pass  # a model outside the registry; the loader reports what is missing
        self._model = load_model_for_dtype(
            None,
            self.model_id,
            model_name=self.model_name,
            dtype=torch.float32,
            device=torch.device("cpu"),
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
            force_download=False,
            height=0,
            width=0,
        ).to(self.device)
        return self._model


class ExportWrapperDepthMpsProvider(_CoreMLMixin, _MpsInfoMixin, ExportWrapperDepthProvider):
    """The same models with a Core ML export that is checked before use."""

    def __init__(self, *, use_coreml=False, recompile_coreml=False, coreml_quantization="auto", **kwargs):
        if "infinidepth" in str(kwargs.get("model_id", "")).lower():
            kwargs["patch_size"] = 16
        super().__init__(**kwargs)
        self.use_coreml = bool(use_coreml)
        self.recompile_coreml = bool(recompile_coreml)
        self.coreml_quantization = str(coreml_quantization).strip().casefold()
        self.info = self._mark_mps_info(self.info)

    def _input_normalization(self, device):
        if "infinidepth" not in self.model_id.lower():
            return super()._input_normalization(device)
        # InfiniDepth takes RGB in [0, 1] and normalizes inside the model.
        return torch.zeros(1, 3, 1, 1, device=device), torch.ones(1, 3, 1, 1, device=device)

    def _run_depth_model(self, tensor: torch.Tensor):
        if "infinidepth" in self.model_id.lower():
            # The shared preprocessing applies ImageNet normalization; undo it.
            from stereo_runtime.depth_provider import _normalization_tensors_for_model

            mean, std = _normalization_tensors_for_model(self.model_id, tensor.device, tensor.dtype)
            tensor = tensor * std + mean
        return super()._run_depth_model(tensor)

    def _coreml_compute_units(self) -> str:
        # Verified on the GPU. InfiniDepth fails to run on the Neural Engine.
        return "gpu"

    def _export_coreml(self, ct, torch_model, path: Path, input_h: int, input_w: int) -> None:
        install_coremltools_workarounds()
        source = export_copy(torch_model)
        example = torch.rand(1, 3, input_h, input_w)
        with torch.no_grad(), fixed_shape_export(source, example), coreml_safe_interpolate():
            traced = torch.jit.freeze(torch.jit.trace(source, example, strict=False))
        precision = ct.precision.FLOAT16
        if "infinidepth" in self.model_id.lower():
            # In Float16 these two give NaN or infinity in its attention.
            precision = ct.transform.FP16ComputePrecision(
                op_selector=lambda op: op.op_type not in {"reduce_max", "sub"}
            )
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="pixel_values", shape=tuple(example.shape), dtype=__import__("numpy").float32)],
            compute_precision=precision,
            compute_units=ct.ComputeUnit.CPU_AND_GPU,
            minimum_deployment_target=ct.target.macOS15,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        mlmodel.save(str(path))

    def _coreml_export_usable(self, model_path, inputs, compute_units: str) -> bool:
        from .coreml_export_check import export_matches_source

        def reference() -> list:
            source = export_copy(self._load_torch_model_for_coreml())
            outputs = []
            for sample in inputs:
                pixels = torch.from_numpy(sample["pixel_values"]).float()
                with torch.no_grad(), fixed_shape_export(source, pixels):
                    outputs.append(source(pixels).float())
            return outputs

        return export_matches_source(
            model_path, self.model_id, inputs, reference, compute_units, recheck=self.recompile_coreml
        )


class ZipDepthMpsProvider(_CoreMLMixin, _MpsInfoMixin, ZipDepthProvider):
    def __init__(
        self,
        *,
        model_id: str,
        model_name: str | None = None,
        device: str | torch.device = "mps",
        cache_dir: str | Path | None = None,
        depth_resolution: int = 384,
        patch_size: int = 32,
        local_files_only: bool = False,
        force_download: bool = False,
        depth_upsample: DepthUpsampleMode = "bilinear",
        depth_upsample_edge_strength: float = 0.35,
        use_coreml: bool = False,
        recompile_coreml: bool = False,
        coreml_quantization: str = "auto",
        use_torch_compile: bool = False,
    ) -> None:
        super().__init__(
            model_id=model_id,
            model_name=model_name,
            device=device,
            cache_dir=cache_dir,
            depth_resolution=depth_resolution,
            patch_size=patch_size,
            local_files_only=local_files_only,
            force_download=force_download,
            depth_upsample=depth_upsample,
            depth_upsample_edge_strength=depth_upsample_edge_strength,
            use_torch_compile=use_torch_compile,
        )
        self.use_coreml = bool(use_coreml)
        self.recompile_coreml = bool(recompile_coreml)
        self.coreml_quantization = str(coreml_quantization).strip().casefold()
        self.info = self._mark_mps_info(replace(self.info, runtime="zipdepth-mps"))

    def _coreml_compute_units(self) -> str:
        # On the Neural Engine depth differs from PyTorch about 20 times more, at the same speed.
        return "gpu"

    def _export_coreml(self, ct, torch_model, path: Path, input_h: int, input_w: int) -> None:
        # ZipDepth-Base pools to sizes MPS cannot handle at some frame shapes, so trace on the CPU.
        super()._export_coreml(ct, export_copy(torch_model), path, input_h, input_w)


TorchMpsDepthProvider = DistillAnyDepthBaseMps
GenericTorchMpsDepthProvider = GenericAutoDepthMpsProvider


def create_pytorch_mps_provider(
    *,
    model_id: str = DISTILL_ANY_DEPTH_BASE_MODEL_ID,
    model_name: str | None = None,
    device: str | torch.device = "mps",
    cache_dir: str | Path | None = None,
    depth_resolution: int = 518,
    patch_size: int | None = 14,
    local_files_only: bool = True,
    force_download: bool = False,
    depth_upsample: DepthUpsampleMode = "bilinear",
    depth_upsample_edge_strength: float = 0.35,
    use_coreml: bool = False,
    recompile_coreml: bool = False,
    coreml_quantization: str = "auto",
    use_torch_compile: bool = False,
):
    if model_id != DISTILL_ANY_DEPTH_BASE_MODEL_ID:
        if "zipdepth" in model_id.lower():
            return ZipDepthMpsProvider(
                model_id=model_id,
                model_name=model_name,
                device=device,
                cache_dir=cache_dir,
                depth_resolution=depth_resolution,
                patch_size=patch_size or 32,
                local_files_only=local_files_only,
                force_download=force_download,
                depth_upsample=depth_upsample,
                depth_upsample_edge_strength=depth_upsample_edge_strength,
                use_coreml=use_coreml,
                recompile_coreml=recompile_coreml,
                coreml_quantization=coreml_quantization,
                use_torch_compile=use_torch_compile,
            )
        provider_class = ExportWrapperDepthMpsProvider if uses_export_loader(model_id) else GenericAutoDepthMpsProvider
        return provider_class(
            model_id=model_id,
            model_name=model_name,
            device=device,
            cache_dir=cache_dir,
            depth_resolution=depth_resolution,
            patch_size=patch_size,
            local_files_only=local_files_only,
            force_download=force_download,
            depth_upsample=depth_upsample,
            depth_upsample_edge_strength=depth_upsample_edge_strength,
            use_coreml=use_coreml,
            recompile_coreml=recompile_coreml,
            coreml_quantization=coreml_quantization,
        )
    return DistillAnyDepthBaseMps(
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        force_download=force_download,
        depth_resolution=depth_resolution,
        patch_size=patch_size,
        depth_upsample=depth_upsample,
        depth_upsample_edge_strength=depth_upsample_edge_strength,
        use_coreml=use_coreml,
        recompile_coreml=recompile_coreml,
        coreml_quantization=coreml_quantization,
    )


__all__ = [
    "CoreMLEngine",
    "GenericAutoDepthMpsProvider",
    "ZipDepthMpsProvider",
    "GenericTorchMpsDepthProvider",
    "DistillAnyDepthBaseMps",
    "TorchMpsDepthProvider",
    "coreml_safe_interpolate",
    "coreml_availability_error",
    "create_pytorch_mps_provider",
    "is_coreml_available",
    "is_mps_torch_available",
]
