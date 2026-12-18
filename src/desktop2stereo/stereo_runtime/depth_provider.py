from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict, field, replace
import importlib
import importlib.util
import os
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .depth_upsample import DepthUpsampleMode, _upsample_depth_canonical
from .model_registry import (
    DEFAULT_DEPTH_OUTPUT_SEMANTICS,
    DepthOutputSemantics,
    resolve_output_semantics,
)
from .output import ensure_bchw, ensure_b1hw
from .precision import PrecisionMode, QUANTIZED_PRECISIONS
from .progress import DownloadProgress, progress_write, status_write
from utils.network import huggingface_endpoint_candidates

DISTILL_ANY_DEPTH_BASE_NAME = "Distill-Any-Depth-Base"
DISTILL_ANY_DEPTH_BASE_MODEL_ID = "lc700x/Distill-Any-Depth-Base-hf"
DISTILL_ANY_DEPTH_BASE_RESOLUTION = 518
DISTILL_ANY_DEPTH_PATCH_SIZE = 14
INFINIDEPTH_PATCH_SIZE = 16
ZIPDEPTH_PATCH_SIZE = 32
HF_ENDPOINT_DEFAULTS = ("https://hf-mirror.com", "https://huggingface.co")
HF_DOWNLOAD_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "*/*",
    "Connection": "close",
}
INFINIDEPTH_ENCODERS = {
    "lc700x/infinidepth-small": "vits16",
    "lc700x/infinidepth-smallplus": "vits16plus",
    "lc700x/infinidepth-base": "vitb16",
    "lc700x/infinidepth-large": "vitl16",
}
_RESOLVED_HF_MODEL_FILES: dict[tuple[str, str], str] = {}
_MODEL_WEIGHT_FILENAMES = ("model.safetensors", "model.pt", "model.ckpt")

def _onnxruntime_available() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def _model_output_semantics(model_id: str) -> DepthOutputSemantics:
    return resolve_output_semantics(str(model_id))


def _model_profile_for(model_name_or_id: str) -> str:
    try:
        from .model_registry import ModelRegistry

        return ModelRegistry.default().get(model_name_or_id).compat_profile or "full-fidelity"
    except KeyError:
        return "full-fidelity"


@dataclass(frozen=True)
class DepthProviderInfo:
    provider: str
    model_name: str
    model_id: str
    depth_resolution: int
    cache_dir: str
    load_mode: str = "online"
    depth_backend: str = "pytorch_cuda"
    runtime: str = "transformers"
    onnx_path: str | None = None
    execution_provider: str | None = None
    fallback_reason: str | None = None
    io_binding: bool = False
    dlpack: bool = False
    native_io_binding: bool = False
    native_output_backing: bool = False
    native_io_reason: str | None = None
    output_device: str | None = None
    trt_lib_dirs: list[str] | None = None
    raw_output_semantics: DepthOutputSemantics | None = None
    dibr_output_semantics: DepthOutputSemantics = DEFAULT_DEPTH_OUTPUT_SEMANTICS
    model_profile: str | None = None
    zero_copy_output: bool = False
    host_readback_bytes: int = 0
    coreml_compute_units: str | None = None
    coreml_compute_plan: dict[str, Any] | None = None
    coreml_artifact_path: str | None = None
    coreml_quantization_profile: str | None = None
    coreml_quantization_metrics: dict[str, Any] | None = None
    temporal_history_weight: float = 0.0
    temporal_change_threshold: float = 0.1
    requested_precision: PrecisionMode | None = None
    executed_precision: PrecisionMode | None = None
    gpu_only: bool = False
    cpu_fallback_rejected: bool = False

    def __post_init__(self) -> None:
        if self.raw_output_semantics is None:
            object.__setattr__(
                self,
                "raw_output_semantics",
                _model_output_semantics(self.model_id),
            )

    def to_report(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DepthProfileResult:
    depth: Any
    preprocess_ms: float
    model_ms: float
    postprocess_ms: float
    cuda_timing_events: dict[str, Any] = field(default_factory=dict)
    execution_slot: int | None = None
    execution_slot_count: int = 1
    slot_wait_ms: float = 0.0
    # Provider-side guards may repair non-finite model output before it reaches
    # normalization. Keep the result metadata explicit for viewer telemetry.
    finite_depth: bool = True
    nonfinite_count: int = 0
    native_depth: Any | None = None
    native_resource_handle: Any | None = None
    native_zero_copy: bool = False
    # True when the runtime applied its shared model-grid depth filter before
    # provider upsampling. This prevents a second, output-resolution blur.
    model_depth_antialias_applied: bool = False
    raw_output_semantics: DepthOutputSemantics = DEFAULT_DEPTH_OUTPUT_SEMANTICS
    dibr_output_semantics: DepthOutputSemantics = DEFAULT_DEPTH_OUTPUT_SEMANTICS
    model_profile: str | None = None
    zero_copy_output: bool = False
    host_readback_bytes: int = 0
    depth_valid: bool = True
    invalid_reason: str | None = None
    display_gamma: float = 1.0

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.model_ms + self.postprocess_ms

    def __post_init__(self) -> None:
        # The preview is intentionally more readable than the physical DIBR
        # response. DA3 Z-depth and FlashDepth concentrate useful geometry in
        # a narrow dark band after inverse-depth normalization, so their debug
        # previews use a display-only gamma. Quantized quality comparisons still
        # use the untouched linear response tensors.
        if self.display_gamma == 1.0:
            profile = (self.model_profile or "").casefold()
            if "spatial-temporal-off" in profile:
                object.__setattr__(self, "display_gamma", 0.35)
            elif self.raw_output_semantics in {"relative_z_depth", "metric_z_depth"}:
                object.__setattr__(self, "display_gamma", 0.4)

    def to_report(self) -> dict[str, Any]:
        return {
            "preprocess_ms": float(self.preprocess_ms),
            "model_ms": float(self.model_ms),
            "postprocess_ms": float(self.postprocess_ms),
            "slot_wait_ms": float(self.slot_wait_ms),
            "total_ms": float(self.total_ms),
            "finite_depth": bool(self.finite_depth),
            "nonfinite_count": int(self.nonfinite_count),
            "native_io_binding": bool(self.native_depth is not None),
            "native_zero_copy": bool(self.native_zero_copy),
            "model_profile": self.model_profile,
            "zero_copy_output": bool(self.zero_copy_output),
            "host_readback_bytes": int(self.host_readback_bytes),
            "depth_valid": bool(self.depth_valid),
            "invalid_reason": self.invalid_reason,
            "raw_output_semantics": self.raw_output_semantics,
            "dibr_output_semantics": self.dibr_output_semantics,
            "display_gamma": float(self.display_gamma),
        }


@dataclass(frozen=True)
class DepthProviderConfig:
    backend: str = "distill_base_nvidia"
    model_id: str = DISTILL_ANY_DEPTH_BASE_MODEL_ID
    model_name: str = DISTILL_ANY_DEPTH_BASE_NAME
    depth_resolution: int = DISTILL_ANY_DEPTH_BASE_RESOLUTION
    patch_size: int = DISTILL_ANY_DEPTH_PATCH_SIZE
    device: str | torch.device = "cuda"
    gpu_only: bool = False
    cache_dir: str | Path | None = None
    onnx_path: str | Path | None = None
    onnx_dtype: str = "auto"
    precision: PrecisionMode = "fp16"
    calibration_dir: str | Path | None = None
    allow_precision_fallback: bool = True
    trt_cache_dir: str | Path | None = None
    engine_path: str | Path | None = None
    local_files_only: bool = True
    force_download: bool = False
    prefer_tensorrt: bool = True
    prefer_native_tensorrt: bool = False
    prefer_onnx: bool = True
    allow_pytorch_fallback: bool = True
    require_tensorrt: bool = False
    use_iobinding: bool = True
    use_dlpack: bool = False
    build_engine: bool = False
    force_rebuild: bool = False
    use_cuda_graph: bool = False
    profile_sync: bool = False
    execution_slot_count: int = 1
    depth_upsample: DepthUpsampleMode = "joint_bilateral"
    depth_upsample_edge_strength: float = 0.35
    use_torch_compile: bool = False
    use_coreml: bool = False
    recompile_coreml: bool = False
    coreml_quantization: str = "auto"


def default_lab_cache_dir() -> Path:
    root = Path(__file__).resolve().parents[2]
    return root / "models"


def _local_transformers_model_source(model_id: str, cache_dir: str | Path) -> tuple[str, bool]:
    from .model_artifacts import find_local_model_snapshot

    snapshot = find_local_model_snapshot(model_id, cache_dir)
    return (str(snapshot), True) if snapshot is not None else (model_id, False)


def distill_base_518_info(cache_dir: str | Path | None = None) -> DepthProviderInfo:
    cache = Path(cache_dir) if cache_dir is not None else default_lab_cache_dir()
    return DepthProviderInfo(
        provider="transformers.AutoModelForDepthEstimation",
        model_name=DISTILL_ANY_DEPTH_BASE_NAME,
        model_id=DISTILL_ANY_DEPTH_BASE_MODEL_ID,
        depth_resolution=DISTILL_ANY_DEPTH_BASE_RESOLUTION,
        cache_dir=str(cache),
    )


def _nearest_multiple(value: int, patch: int) -> int:
    down = (value // patch) * patch
    up = down + patch
    return max(1, up if abs(up - value) <= abs(value - down) else down)


def _model_input_size(
    height: int,
    width: int,
    target: int,
    patch: int,
    *,
    short_side: bool = False,
) -> tuple[int, int]:
    reference = min(height, width) if short_side else max(height, width)
    scale = target / float(reference) if reference != target else 1.0
    resized_h = max(1, int(round(height * scale)))
    resized_w = max(1, int(round(width * scale)))
    return _nearest_multiple(resized_h, patch), _nearest_multiple(resized_w, patch)


def _is_zipdepth_model(model_id: str) -> bool:
    return "zipdepth" in str(model_id).lower()


def _is_depthpro_v1_model(model_id: str) -> bool:
    model_lower = str(model_id).lower()
    return "depthpro" in model_lower and "depthpro2" not in model_lower and "depth-pro-2" not in model_lower


def _model_input_size_for_model(
    height: int, width: int, target: int, patch: int, model_id: str
) -> tuple[int, int]:
    if _is_depthpro_v1_model(model_id):
        # apple/DepthPro-hf fixes inference at 1536x1536, independent of the
        # captured frame aspect ratio.  Its multi-scale encoder cannot consume
        # a short side below 384px (0.25 * 1536).
        edge = max(1, int(target))
        return edge, edge
    return _model_input_size(
        height,
        width,
        target,
        patch,
        short_side=_is_zipdepth_model(model_id),
    )


MIN_DEPTH_RESPONSE = 1.0e-6


def _normalize_depth_canonical(
    depth: torch.Tensor,
    subsample_cap: int = 6_144,
) -> torch.Tensor:
    """Normalize an already canonical ``[B, 1, H, W]`` float tensor.

    Model postprocessing calls this after shape/dtype conversion and optional
    semantic conversion. Keeping the inner implementation separate avoids
    running ``ensure_b1hw`` and ``.float()`` twice for every depth frame.
    """
    # Sanitise every non-finite value before percentile selection. Replacing
    # +Inf after normalisation is too late: Inf wins the 98th-percentile bound
    # and collapses the otherwise valid frame to near-black.
    depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    flat = depth.flatten(start_dim=2)
    count = flat.shape[-1]
    if count <= 1:
        amin = flat.amin(dim=-1).view(depth.shape[0], 1, 1, 1)
        amax = flat.amax(dim=-1).view(depth.shape[0], 1, 1, 1)
    else:
        sampled = flat
        if count > subsample_cap:
            step = (count + subsample_cap - 1) // subsample_cap
            sampled = flat[..., ::step]
        sample_count = sampled.shape[-1]
        lo_idx = min(sample_count - 1, max(0, int(round(0.02 * (sample_count - 1)))))
        hi_idx = min(sample_count - 1, max(0, int(round(0.98 * (sample_count - 1)))))
        sorted_vals = torch.sort(sampled, dim=-1).values
        amin = sorted_vals[..., lo_idx].view(depth.shape[0], 1, 1, 1)
        amax = sorted_vals[..., hi_idx].view(depth.shape[0], 1, 1, 1)
    normalized = (depth - amin) / (amax - amin).clamp_min(1e-6)
    if normalized.is_floating_point():
        # fp16 depth sources can poison normalization with NaN/Inf; sanitize
        # at this choke point so every downstream consumer (synthesis, warp,
        # host-frame pack) only ever sees finite [0,1] depth.
        normalized = torch.nan_to_num(normalized, nan=1.0, posinf=1.0, neginf=0.0)
    # Keep the far plane strictly positive. Downstream diagnostics and the
    # INT8 validation gate reject zero-valued depth even though an exact zero
    # is visually equivalent to the normalized far bound.
    return normalized.clamp(MIN_DEPTH_RESPONSE, 1)


def _normalize_depth(depth: torch.Tensor, subsample_cap: int = 6_144) -> torch.Tensor:
    """Normalize arbitrary model-shaped depth while preserving compatibility."""
    return _normalize_depth_canonical(ensure_b1hw(depth).float(), subsample_cap)


def _convert_depth_output_to_dibr_response(
    depth: torch.Tensor,
    output_semantics: DepthOutputSemantics,
) -> torch.Tensor:
    """Convert a model output to D2S's near=1, far=0 response.

    Relative inverse-depth and disparity outputs already have the response
    direction required by the DIBR solver. Relative/metric Z-depth outputs
    increase with distance, so they must be inverted before percentile
    normalization. The conversion happens before normalization so it remains
    independent of the model's arbitrary scale and offset.
    """
    depth = ensure_b1hw(depth).float()
    if output_semantics in {"relative_z_depth", "metric_z_depth"}:
        depth = depth.clamp_min(5e-3).reciprocal()
    elif output_semantics not in {"relative_inverse_depth", "raw_disparity"}:
        raise ValueError(f"unsupported depth output semantics: {output_semantics!r}")
    return depth


def _postprocess_model_depth(
    depth: torch.Tensor,
    model_id: str,
    *,
    validate: bool = True,
) -> torch.Tensor:
    if not validate:
        # GPU fast path: every operation stays queued on the model stream.
        # _normalize_depth_canonical sanitizes non-finite values and clamps
        # the result to [MIN_DEPTH_RESPONSE, 1], so the returned tensor is
        # still finite and strictly positive without host synchronization.
        return _postprocess_model_depth_fast(depth, model_id)
    raw = ensure_b1hw(depth).float()
    finite_values = raw[torch.isfinite(raw)]
    if finite_values.numel() == 0:
        raise RuntimeError(f"invalid raw depth for {model_id}: no finite values")
    finite_range = float(finite_values.amax() - finite_values.amin())
    if finite_range <= 1e-8:
        raise RuntimeError(
            f"invalid raw depth for {model_id}: constant finite output (range={finite_range:.3e})"
        )
    output_semantics = _model_output_semantics(model_id)
    normalized = _normalize_depth_canonical(
        _convert_depth_output_to_dibr_response(raw, output_semantics)
    )
    if not bool(torch.isfinite(normalized).all()) or int((normalized == 0).sum()) != 0:
        raise RuntimeError(f"invalid normalized depth for {model_id}: non-finite or zero values")
    normalized_range = float(normalized.amax() - normalized.amin())
    if normalized_range <= 1e-6:
        raise RuntimeError(
            f"invalid normalized depth for {model_id}: constant output (range={normalized_range:.3e})"
        )
    return normalized


def _postprocess_model_depth_fast(depth: torch.Tensor, model_id: str) -> torch.Tensor:
    """Normalize decoded GPU output without a per-frame host sync.

    Degenerate-output gates run on the initial frames and periodically at the
    provider boundary. This hot path still keeps the production contract
    unconditionally: non-finite values are sanitized and every returned value
    is clamped into ``[MIN_DEPTH_RESPONSE, 1]``.
    """
    raw = ensure_b1hw(depth).float()
    converted = _convert_depth_output_to_dibr_response(
        raw, _model_output_semantics(model_id)
    )
    return _normalize_depth_canonical(converted)


def _depth_outputs_match(
    eager_output: Any,
    compiled_output: Any,
    model_id: str,
    *,
    min_cosine: float = 0.99,
    max_mean_abs_diff: float = 0.05,
) -> tuple[bool, float, float]:
    eager_depth = _postprocess_model_depth(_extract_depth_output(eager_output), model_id)
    compiled_depth = _postprocess_model_depth(_extract_depth_output(compiled_output), model_id)
    eager_flat = eager_depth.detach().float().flatten()
    compiled_flat = compiled_depth.detach().float().flatten()
    mean_abs_diff = float((eager_flat - compiled_flat).abs().mean())
    eager_centered = eager_flat - eager_flat.mean()
    compiled_centered = compiled_flat - compiled_flat.mean()
    denom = eager_centered.square().sum().sqrt() * compiled_centered.square().sum().sqrt()
    cosine = float((eager_centered * compiled_centered).sum() / denom.clamp_min(1e-12))
    return cosine >= min_cosine and mean_abs_diff <= max_mean_abs_diff, cosine, mean_abs_diff


def _is_infinidepth_model(model_id: str) -> bool:
    return "infinidepth" in str(model_id).lower()


def _is_native_family_model(model_name_or_id: str) -> bool:
    try:
        from .model_registry import ModelRegistry

        return ModelRegistry.default().get(model_name_or_id).family in {
            "depth-pro-2",
            "moge-3",
            "flashdepth",
        }
    except KeyError:
        return False


def _infinidepth_encoder_for_model(model_id: str) -> str:
    return INFINIDEPTH_ENCODERS.get(str(model_id).strip().lower(), "vitl16")


def _find_local_model_weight(model_dir: str | Path) -> str | None:
    root = Path(model_dir)
    if not root.exists():
        return None
    for filename in _MODEL_WEIGHT_FILENAMES:
        direct = root / filename
        if _is_valid_model_weight_file(direct):
            return str(direct)
        for path in root.rglob(filename):
            if _is_valid_model_weight_file(path):
                return str(path)
    for path in root.rglob("*.pth"):
        if _is_valid_model_weight_file(path):
            return str(path)
    return None


def _is_valid_model_weight_file(path: str | Path) -> bool:
    try:
        p = Path(path)
        return p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def _remove_invalid_model_weight(path: str | Path) -> None:
    try:
        p = Path(path)
        if p.exists() and p.stat().st_size <= 0:
            p.unlink()
    except OSError:
        pass


def _download_hf_file_direct(model_id: str, filename: str, cache_dir: str | Path, endpoint: str) -> str:
    from urllib.request import Request, urlopen
    from .model_registry import resolve_model_dir

    target_dir = resolve_model_dir(model_id, cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / filename
    tmp = target.with_suffix(target.suffix + ".tmp")
    url = _hf_resolve_url(endpoint, model_id, filename)
    _progress_print(f"[Main] Direct model download fallback: {url} -> {target}")
    request = Request(url, headers=HF_DOWNLOAD_HEADERS)
    with urlopen(request, timeout=30) as response, open(tmp, "wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    if not _is_valid_model_weight_file(tmp):
        _remove_invalid_model_weight(tmp)
        raise FileNotFoundError(f"direct download produced empty model weight: {target}")
    os.replace(tmp, target)
    return str(target)


def _progress_print(message):
    progress_write(str(message))


@contextmanager
def _hf_download_progress_patch():
    originals = []
    try:
        for module_name, attr in (
            ("huggingface_hub.utils.tqdm", "tqdm"),
            ("huggingface_hub.file_download", "tqdm"),
            ("huggingface_hub._snapshot_download", "hf_tqdm"),
        ):
            module = importlib.import_module(module_name)
            originals.append((module, attr, getattr(module, attr, None)))
            setattr(module, attr, DownloadProgress)
        yield
    finally:
        for module, attr, original in reversed(originals):
            if original is not None:
                setattr(module, attr, original)


@contextmanager
def _hf_endpoint(endpoint: str):
    previous = os.environ.get("HF_ENDPOINT")
    os.environ["HF_ENDPOINT"] = endpoint
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HF_ENDPOINT", None)
        else:
            os.environ["HF_ENDPOINT"] = previous


def _hf_endpoint_candidates() -> tuple[str, ...]:
    endpoint = os.environ.get("HF_ENDPOINT")
    if endpoint:
        if endpoint in HF_ENDPOINT_DEFAULTS:
            return (endpoint,) + tuple(candidate for candidate in HF_ENDPOINT_DEFAULTS if candidate != endpoint)
        return (endpoint,)
    return huggingface_endpoint_candidates()


def _hf_resolve_url(endpoint: str, model_id: str, filename: str = "") -> str:
    base = endpoint.rstrip("/")
    if filename:
        return f"{base}/{model_id}/resolve/main/{filename}"
    return f"{base}/{model_id}"


def _probe_download_url(url: str, opener: Callable[..., Any] | None = None) -> bool:
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    open_url = opener or urlopen
    for method in ("HEAD", "GET"):
        headers = dict(HF_DOWNLOAD_HEADERS)
        if method == "GET":
            headers["Range"] = "bytes=0-0"
        try:
            request = Request(url, headers=headers, method=method)
            with open_url(request, timeout=10) as response:
                final_url = getattr(response, "url", None) or response.geturl()
                status = getattr(response, "status", None) or response.getcode()
                length = response.headers.get("Content-Length", "unknown")
                ctype = response.headers.get("Content-Type", "unknown")
                _progress_print(
                    f"[Main] Download probe {method}: HTTP {status}, "
                    f"size={length}, type={ctype}, final={final_url}"
                )
                return True
        except HTTPError as exc:
            _progress_print(f"[Main] Download probe {method} failed: HTTP {exc.code} {exc.reason}, url={exc.geturl()}")
        except Exception as exc:
            _progress_print(f"[Main] Download probe {method} failed: {type(exc).__name__}: {exc}")
    return False


def _reachable_hf_endpoints(model_id: str) -> tuple[str, ...]:
    reachable = []
    for endpoint in _hf_endpoint_candidates():
        model_url = _hf_resolve_url(endpoint, model_id)
        _progress_print(f"[Main] Checking model download endpoint: {model_url}")
        if _probe_download_url(model_url):
            reachable.append(endpoint)
    if not reachable:
        candidates = ", ".join(_hf_endpoint_candidates())
        raise RuntimeError(
            f"unable to access model download endpoints ({candidates}). "
            "Please check your network or enable VPN, then retry."
        )
    return tuple(reachable)


def _load_hf_with_endpoint_fallback(
    load_fn: Callable[[str], Any],
    model_id: str,
    *,
    local_first: Callable[[], Any] | None = None,
):
    """Load a HuggingFace model, preferring the local cache over the network.

    ``_reachable_hf_endpoints`` raises when every mirror is unreachable (DNS
    down, offline, VPN off). That must not gate startup when the weights are
    already fully cached locally, so callers pass ``local_first`` to attempt
    ``from_pretrained(..., local_files_only=True)`` before any network I/O.
    Only when the local cache is incomplete does this fall through to the
    endpoint probe + download path.
    """
    if local_first is not None:
        try:
            return local_first()
        except Exception as exc:
            _progress_print(
                f"[Main] Local cache load failed ({type(exc).__name__}); "
                "probing download endpoints"
            )
    last_error = None
    for endpoint in _reachable_hf_endpoints(model_id):
        model_url = _hf_resolve_url(endpoint, model_id)
        _progress_print(f"[Main] Loading depth model from {endpoint}: {model_id}")
        _progress_print(f"[Main] Model download URL: {model_url}")
        _probe_download_url(model_url)
        try:
            with _hf_endpoint(endpoint), _hf_download_progress_patch():
                return load_fn(model_id)
        except Exception as exc:
            last_error = exc
            _progress_print(f"[Main] Depth model load failed from {endpoint}: {type(exc).__name__}: {exc}")
    raise last_error


def _print_download_preparing_progress(filename):
    _progress_print(f"[Main] Preparing download {filename}: waiting for server response...")


def _raise_model_resolution_error(model_id: str, last_error: Exception | None, *, local_only: bool) -> None:
    scope = "local InfiniDepth weights" if local_only else "InfiniDepth weights"
    if last_error is None:
        raise RuntimeError(f"unable to resolve {scope} for {model_id!r}")
    raise RuntimeError(
        f"unable to resolve {scope} for {model_id!r}: "
        f"{type(last_error).__name__}: {last_error}"
    ) from last_error


def _resolve_hf_model_file(
    model_id: str,
    cache_dir: str | Path,
    *,
    local_files_only: bool = False,
    force_download: bool = False,
) -> str:
    from huggingface_hub import hf_hub_download

    filenames = _MODEL_WEIGHT_FILENAMES
    cache_dir_text = str(cache_dir)
    cache_key = (str(model_id), str(Path(cache_dir).resolve()))
    if not force_download:
        cached = _RESOLVED_HF_MODEL_FILES.get(cache_key)
        if cached and _is_valid_model_weight_file(cached):
            return cached
        if cached:
            _remove_invalid_model_weight(cached)
            _RESOLVED_HF_MODEL_FILES.pop(cache_key, None)
        from .model_registry import resolve_model_dir

        local_path = _find_local_model_weight(resolve_model_dir(model_id, cache_dir))
        if local_path:
            _progress_print(f"[Main] Depth model local weight hit: {local_path}")
            _RESOLVED_HF_MODEL_FILES[cache_key] = local_path
            return local_path
    last_error: Exception | None = None
    _progress_print(f"[Main] Runtime preparation: checking depth model {model_id}")
    if not force_download:
        _progress_print(f"[Main] Checking local depth model cache: {model_id} in {cache_dir_text}")
        for filename in filenames:
            try:
                path = hf_hub_download(
                    repo_id=model_id,
                    filename=filename,
                    cache_dir=cache_dir_text,
                    local_files_only=True,
                )
                if not _is_valid_model_weight_file(path):
                    _remove_invalid_model_weight(path)
                    raise FileNotFoundError(f"cached model weight is empty: {path}")
                _progress_print(f"[Main] Depth model cache hit: {path}")
                _RESOLVED_HF_MODEL_FILES[cache_key] = path
                return path
            except Exception as exc:
                last_error = exc
    if local_files_only:
        _raise_model_resolution_error(model_id, last_error, local_only=True)

    for endpoint in _reachable_hf_endpoints(model_id):
        _progress_print(f"[Main] Depth model not found in local cache; preparing download from {endpoint}: {model_id}")
        with _hf_endpoint(endpoint):
            for filename in filenames:
                try:
                    _progress_print(
                        f"[Main] Preparing depth model download: {model_id}/{filename} "
                        f"to {cache_dir_text}. First download may take several minutes."
                    )
                    status_write(
                        f"Downloading depth model weights: {model_id}/{filename}. "
                        "The first download may take several minutes; see the progress bar above."
                    )
                    download_url = _hf_resolve_url(endpoint, model_id, filename)
                    _progress_print(f"[Main] Model download URL: {download_url}")
                    _probe_download_url(download_url)
                    _print_download_preparing_progress(filename)
                    path = hf_hub_download(
                        repo_id=model_id,
                        filename=filename,
                        cache_dir=cache_dir_text,
                        force_download=force_download,
                        tqdm_class=DownloadProgress,
                    )
                    if not _is_valid_model_weight_file(path):
                        _remove_invalid_model_weight(path)
                        path = hf_hub_download(
                            repo_id=model_id,
                            filename=filename,
                            cache_dir=cache_dir_text,
                            force_download=True,
                            tqdm_class=DownloadProgress,
                        )
                    if not _is_valid_model_weight_file(path):
                        _remove_invalid_model_weight(path)
                        path = _download_hf_file_direct(model_id, filename, cache_dir, endpoint)
                    status_write(
                        "Depth model weights downloaded; preparing the next step."
                    )
                    _RESOLVED_HF_MODEL_FILES[cache_key] = path
                    return path
                except Exception as exc:
                    last_error = exc
                    try:
                        path = _download_hf_file_direct(model_id, filename, cache_dir, endpoint)
                        status_write(
                            "Depth model weights downloaded; preparing the next step."
                        )
                        _RESOLVED_HF_MODEL_FILES[cache_key] = path
                        return path
                    except Exception as direct_exc:
                        last_error = direct_exc
                    _progress_print(f"[Main] Depth model download failed from {endpoint}: {type(exc).__name__}: {exc}")
    _raise_model_resolution_error(model_id, last_error, local_only=False)


class DistillAnyDepthBase518:
    def __init__(
        self,
        *,
        device: str | torch.device = "cuda",
        cache_dir: str | Path | None = None,
        dtype: torch.dtype | None = None,
        local_files_only: bool = False,
        force_download: bool = False,
        use_torch_compile: bool = False,
        depth_upsample: DepthUpsampleMode = "bilinear",
        depth_upsample_edge_strength: float = 0.35,
    ) -> None:
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_lab_cache_dir()
        self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
        self.local_files_only = bool(local_files_only)
        self.force_download = bool(force_download)
        self.use_torch_compile = bool(use_torch_compile)
        self._compiled_runner = None
        self.depth_upsample = depth_upsample
        self.depth_upsample_edge_strength = float(depth_upsample_edge_strength)
        self.info = DepthProviderInfo(
            provider="transformers.AutoModelForDepthEstimation",
            model_name=DISTILL_ANY_DEPTH_BASE_NAME,
            model_id=DISTILL_ANY_DEPTH_BASE_MODEL_ID,
            depth_resolution=DISTILL_ANY_DEPTH_BASE_RESOLUTION,
            cache_dir=str(self.cache_dir),
            load_mode="local_files_only" if self.local_files_only else "online_force_download" if self.force_download else "online",
            depth_backend="pytorch_cuda" if self.device.type == "cuda" else "pytorch_cpu",
            runtime="transformers",
        )
        self._model = None

    def load(self):
        if self._model is not None:
            return self._model

        from transformers import AutoModelForDepthEstimation

        kwargs = {
            "cache_dir": str(self.cache_dir),
            "dtype": self.dtype,
            "weights_only": True,
            "local_files_only": self.local_files_only,
            "force_download": self.force_download,
        }
        model_source, snapshot_cached = (
            (DISTILL_ANY_DEPTH_BASE_MODEL_ID, False)
            if self.force_download
            else _local_transformers_model_source(
                DISTILL_ANY_DEPTH_BASE_MODEL_ID,
                self.cache_dir,
            )
        )
        load_from_source = (
            model_source if snapshot_cached or self.local_files_only else DISTILL_ANY_DEPTH_BASE_MODEL_ID
        )
        if self.local_files_only:
            # Explicit offline mode: never touch the network.
            model = AutoModelForDepthEstimation.from_pretrained(
                load_from_source,
                **kwargs,
            )
        else:
            model = _load_hf_with_endpoint_fallback(
                lambda model_id: AutoModelForDepthEstimation.from_pretrained(model_id, **kwargs),
                DISTILL_ANY_DEPTH_BASE_MODEL_ID,
                # Already-downloaded weights must load without network access
                # (the endpoint probe hard-fails when offline/DNS is down).
                local_first=(
                    None
                    if self.force_download
                    else lambda: AutoModelForDepthEstimation.from_pretrained(
                        model_source,
                        cache_dir=str(self.cache_dir),
                        dtype=self.dtype,
                        weights_only=True,
                        local_files_only=True,
                    )
                ),
            )

        self._model = model.to(self.device).eval()
        return self._model

    def predict(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.predict_profile(rgb).depth

    def predict_profile(self, rgb: torch.Tensor) -> DepthProfileResult:
        def sync() -> None:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()

        sync()
        start = time.perf_counter()
        rgb = ensure_bchw(rgb, name="rgb").to(self.device).float().clamp(0, 1)
        _, _, height, width = rgb.shape
        input_h, input_w = _model_input_size(
            height,
            width,
            DISTILL_ANY_DEPTH_BASE_RESOLUTION,
            DISTILL_ANY_DEPTH_PATCH_SIZE,
        )

        tensor = F.interpolate(
            rgb,
            size=(input_h, input_w),
            mode="bicubic" if self.device.type == "cuda" else "bilinear",
            align_corners=False,
            antialias=True if self.device.type == "cuda" else False,
        ).to(self.dtype)

        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
        sync()
        preprocess_ms = (time.perf_counter() - start) * 1000.0

        sync()
        start = time.perf_counter()
        predicted = self._run_depth_model(tensor).predicted_depth
        sync()
        model_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        depth = _postprocess_model_depth(predicted, DISTILL_ANY_DEPTH_BASE_MODEL_ID)
        depth = _upsample_depth_canonical(
            depth,
            height,
            width,
            rgb=rgb,
            mode=self.depth_upsample,
            edge_strength=self.depth_upsample_edge_strength,
        )
        sync()
        postprocess_ms = (time.perf_counter() - start) * 1000.0
        return DepthProfileResult(
            depth,
            preprocess_ms,
            model_ms,
            postprocess_ms,
            raw_output_semantics=_model_output_semantics(DISTILL_ANY_DEPTH_BASE_MODEL_ID),
        )

    def _run_depth_model(self, tensor: torch.Tensor):
        """Model-call hook; override to route through an alternate engine.

        Must be safe to call from multiple threads (parallel depth slots);
        the default runs the torch module with the CUDA autocast policy.
        """
        model = self.load()
        use_autocast = self.device.type == "cuda" and self.dtype == torch.float16
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type, enabled=use_autocast
        ):
            return model(pixel_values=tensor)


class GenericAutoDepthProvider:
    def __init__(
        self,
        *,
        model_id: str,
        model_name: str | None = None,
        device: str | torch.device = "cuda",
        cache_dir: str | Path | None = None,
        dtype: torch.dtype | None = None,
        depth_resolution: int = DISTILL_ANY_DEPTH_BASE_RESOLUTION,
        patch_size: int | None = DISTILL_ANY_DEPTH_PATCH_SIZE,
        local_files_only: bool = False,
        force_download: bool = False,
        use_torch_compile: bool = False,
        depth_upsample: DepthUpsampleMode = "bilinear",
        depth_upsample_edge_strength: float = 0.35,
    ) -> None:
        self.model_id = model_id
        self.model_name = model_name or model_id.rsplit("/", 1)[-1].replace("-hf", "")
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_lab_cache_dir()
        self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
        self.depth_resolution = int(depth_resolution)
        self.patch_size = patch_size
        self.local_files_only = bool(local_files_only)
        self.force_download = bool(force_download)
        self.use_torch_compile = bool(use_torch_compile)
        self._compiled_runner = None
        self.depth_upsample = depth_upsample
        self.depth_upsample_edge_strength = float(depth_upsample_edge_strength)
        self.info = DepthProviderInfo(
            provider="transformers.AutoModelForDepthEstimation",
            model_name=self.model_name,
            model_id=self.model_id,
            depth_resolution=self.depth_resolution,
            cache_dir=str(self.cache_dir),
            load_mode="local_files_only" if self.local_files_only else "online_force_download" if self.force_download else "online",
            depth_backend="pytorch_cuda" if self.device.type == "cuda" else "pytorch_cpu",
            runtime="transformers-generic",
        )
        self._model = None

    def load(self):
        if self._model is not None:
            return self._model

        from transformers import AutoModelForDepthEstimation

        kwargs = {
            "cache_dir": str(self.cache_dir),
            "dtype": self.dtype,
            "weights_only": True,
            "local_files_only": self.local_files_only,
            "force_download": self.force_download,
        }
        model_source, snapshot_cached = (
            (self.model_id, False)
            if self.force_download
            else _local_transformers_model_source(self.model_id, self.cache_dir)
        )
        load_from_source = (
            model_source if snapshot_cached or self.local_files_only else self.model_id
        )
        if self.local_files_only:
            # Explicit offline mode: never touch the network.
            model = AutoModelForDepthEstimation.from_pretrained(
                load_from_source,
                **kwargs,
            )
        else:
            model = _load_hf_with_endpoint_fallback(
                lambda model_id: AutoModelForDepthEstimation.from_pretrained(model_id, **kwargs),
                self.model_id,
                # Already-downloaded weights must load without network access.
                local_first=(
                    None
                    if self.force_download
                    else lambda: AutoModelForDepthEstimation.from_pretrained(
                        load_from_source,
                        cache_dir=str(self.cache_dir),
                        dtype=self.dtype,
                        weights_only=True,
                        local_files_only=True,
                    )
                ),
            )
        self._model = model.to(self.device).eval()
        return self._model

    def _run_depth_model_eager(self, tensor):
        use_autocast = self.device.type == "cuda" and self.dtype == torch.float16
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=use_autocast):
            return self.load()(pixel_values=tensor)

    def _run_depth_model(self, tensor):
        if not self.use_torch_compile:
            return self._run_depth_model_eager(tensor)
        if self._compiled_runner is None:
            self._compiled_runner = torch.compile(
                self._run_depth_model_eager,
                dynamic=False,
                fullgraph=False,
            )
        if not self._compiled_validated:
            eager_output = self._run_depth_model_eager(tensor)
            compiled_output = self._compiled_runner(tensor)
            matches, cosine, mean_abs_diff = _depth_outputs_match(
                eager_output,
                compiled_output,
                self.model_name,
            )
            if not matches:
                reason = (
                    "torch.compile quality mismatch "
                    f"cosine={cosine:.6f} mean_abs_diff={mean_abs_diff:.6f}; using GPU eager"
                )
                print(f"[DepthBackend] {self.model_name}: {reason}", flush=True)
                self.use_torch_compile = False
                self._compiled_runner = None
                return eager_output
            self._compiled_validated = True
            return compiled_output
        return self._compiled_runner(tensor)

    def predict(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.predict_profile(rgb).depth

    def predict_profile(self, rgb: torch.Tensor) -> DepthProfileResult:
        cuda_events: dict[str, Any] = {}
        record_stages = os.environ.get("D2S_CUDA_STAGE_EVENTS", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

        def record(name: str) -> None:
            if not record_stages or self.device.type != "cuda":
                return
            try:
                event = torch.cuda.Event(blocking=False, enable_timing=True)
                event.record(torch.cuda.current_stream(self.device))
                cuda_events[name] = event
            except Exception:
                pass

        record("depth_pre_start")
        start = time.perf_counter()
        rgb = ensure_bchw(rgb, name="rgb").to(self.device).float().clamp(0, 1)
        _, _, height, width = rgb.shape
        input_h, input_w = _model_input_size_for_model(
            height,
            width,
            self.depth_resolution,
            self.patch_size or 1,
            self.model_id,
        )

        if _is_depthpro_v1_model(self.model_id):
            # Match apple/DepthPro-hf's official processor: rescale and
            # ImageNet-normalize in FP32, then resize to 1536x1536 without
            # antialiasing before handing the tensor to the network.
            mean, std = _normalization_tensors_for_model(self.model_id, self.device, torch.float32)
            tensor = ((rgb - mean) / std)
            tensor = F.interpolate(
                tensor,
                size=(input_h, input_w),
                mode="bilinear",
                align_corners=False,
                antialias=False,
            ).to(self.dtype)
        else:
            is_zipdepth = _is_zipdepth_model(self.model_id)
            use_bicubic = self.device.type == "cuda" and not is_zipdepth
            tensor = F.interpolate(
                rgb,
                size=(input_h, input_w),
                mode="bicubic" if use_bicubic else "bilinear",
                align_corners=False,
                antialias=use_bicubic or is_zipdepth,
            ).to(self.dtype)

            mean, std = _normalization_tensors_for_model(self.model_id, self.device, self.dtype)
            tensor = (tensor - mean) / std
        record("depth_pre_end")
        preprocess_ms = (time.perf_counter() - start) * 1000.0

        record("depth_model_start")
        start = time.perf_counter()
        output = self._run_depth_model(tensor)
        predicted = _extract_depth_output(output)
        record("depth_model_end")
        model_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        record("depth_post_start")
        record("depth_norm_start")
        depth = _postprocess_generic_depth(predicted, self.model_id)
        record("depth_norm_end")
        record("depth_upsample_start")
        depth = _upsample_depth_canonical(
            depth,
            height,
            width,
            rgb=rgb,
            mode=self.depth_upsample,
            edge_strength=self.depth_upsample_edge_strength,
        )
        record("depth_upsample_end")
        record("depth_post_end")
        postprocess_ms = (time.perf_counter() - start) * 1000.0
        return DepthProfileResult(
            depth,
            preprocess_ms,
            model_ms,
            postprocess_ms,
            cuda_timing_events=cuda_events,
            raw_output_semantics=_model_output_semantics(self.model_id),
        )


class InfiniDepthProvider:
    def __init__(
        self,
        *,
        model_id: str,
        model_name: str | None = None,
        device: str | torch.device = "cuda",
        cache_dir: str | Path | None = None,
        dtype: torch.dtype | None = None,
        depth_resolution: int = DISTILL_ANY_DEPTH_BASE_RESOLUTION,
        local_files_only: bool = False,
        force_download: bool = False,
        depth_upsample: DepthUpsampleMode = "bilinear",
        depth_upsample_edge_strength: float = 0.35,
    ) -> None:
        self.model_id = model_id
        self.model_name = model_name or model_id.rsplit("/", 1)[-1]
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_lab_cache_dir()
        self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
        self.depth_resolution = int(depth_resolution)
        self.encoder = _infinidepth_encoder_for_model(model_id)
        self.local_files_only = bool(local_files_only)
        self.force_download = bool(force_download)
        self.depth_upsample = depth_upsample
        self.depth_upsample_edge_strength = float(depth_upsample_edge_strength)
        self.info = DepthProviderInfo(
            provider="stereo_runtime.model_impl.InfiniDepth.api.InfiniDepthModel",
            model_name=self.model_name,
            model_id=self.model_id,
            depth_resolution=self.depth_resolution,
            cache_dir=str(self.cache_dir),
            load_mode="local_files_only" if self.local_files_only else "online_force_download" if self.force_download else "online",
            depth_backend="pytorch_cuda" if self.device.type == "cuda" else "pytorch_cpu",
            runtime="infinidepth",
        )
        self._model = None

    def load(self):
        if self._model is not None:
            return self._model

        from stereo_runtime.model_impl.InfiniDepth.api import InfiniDepthModel

        model_path = _resolve_hf_model_file(
            self.model_id,
            self.cache_dir,
            local_files_only=self.local_files_only,
            force_download=self.force_download,
        )
        model = InfiniDepthModel(model_path=model_path, encoder=self.encoder)
        self._model = model.to(self.device, dtype=self.dtype).eval()
        return self._model

    def predict(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.predict_profile(rgb).depth

    def predict_profile(self, rgb: torch.Tensor) -> DepthProfileResult:
        def sync() -> None:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()

        sync()
        start = time.perf_counter()
        rgb = ensure_bchw(rgb, name="rgb").to(self.device).float().clamp(0, 1)
        _, _, height, width = rgb.shape
        input_h, input_w = _model_input_size(
            height,
            width,
            self.depth_resolution,
            INFINIDEPTH_PATCH_SIZE,
        )

        tensor = F.interpolate(
            rgb,
            size=(input_h, input_w),
            mode="bicubic" if self.device.type == "cuda" else "bilinear",
            align_corners=False,
            antialias=True if self.device.type == "cuda" else False,
        ).to(self.dtype)
        sync()
        preprocess_ms = (time.perf_counter() - start) * 1000.0

        model = self.load()
        use_autocast = self.device.type == "cuda" and self.dtype == torch.float16
        sync()
        start = time.perf_counter()
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=use_autocast):
            predicted = model.predict_disparity(tensor, fp32=self.dtype != torch.float16)
        sync()
        model_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        depth = _postprocess_model_depth(predicted, self.model_id)
        depth = _upsample_depth_canonical(
            depth,
            height,
            width,
            rgb=rgb,
            mode=self.depth_upsample,
            edge_strength=self.depth_upsample_edge_strength,
        )
        sync()
        postprocess_ms = (time.perf_counter() - start) * 1000.0
        return DepthProfileResult(
            depth,
            preprocess_ms,
            model_ms,
            postprocess_ms,
            raw_output_semantics=_model_output_semantics(self.model_id),
        )


class ZipDepthProvider(GenericAutoDepthProvider):
    """ZipDepth Base and NPU checkpoint runner for CPU and PyTorch accelerators."""

    def __init__(self, *, use_torch_compile: bool = False, **kwargs) -> None:
        kwargs.setdefault("depth_resolution", 384)
        kwargs.setdefault("patch_size", ZIPDEPTH_PATCH_SIZE)
        super().__init__(**kwargs)
        self.use_torch_compile = bool(use_torch_compile)
        self._eager_model = None
        self._compiled_model = None
        self._compile_failure_logged = False
        self.info = replace(
            self.info,
            provider="stereo_runtime.model_impl.zipdepth.ZipDepth",
            runtime="zipdepth",
        )

    def predict_profile(self, rgb: torch.Tensor) -> DepthProfileResult:
        rgb = ensure_bchw(rgb, name="rgb").to(device=self.device, dtype=torch.float32)
        rgb = torch.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
        return super().predict_profile(rgb)

    def load(self):
        if self._model is not None:
            return self._model

        from .model_artifacts import ZIPDEPTH_CHECKPOINT_FILENAMES, ensure_model_downloaded
        from .model_registry import ModelRegistry, resolve_model_dir
        from stereo_runtime.model_impl.zipdepth import create_model

        registry = ModelRegistry.default()
        try:
            spec = registry.get(self.model_name)
        except KeyError:
            spec = None
        if spec is None or spec.family not in ZIPDEPTH_CHECKPOINT_FILENAMES:
            spec = registry.get(self.model_id)
        ensure_model_downloaded(
            spec,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
            force_download=self.force_download,
        )
        checkpoint_path = (
            resolve_model_dir(self.model_id, self.cache_dir)
            / ZIPDEPTH_CHECKPOINT_FILENAMES[spec.family]
        )
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if isinstance(checkpoint.get(key), dict):
                    checkpoint = checkpoint[key]
                    break
        if not isinstance(checkpoint, dict):
            raise RuntimeError(f"unsupported ZipDepth checkpoint format: {checkpoint_path}")
        state_dict = {}
        for key, value in checkpoint.items():
            normalized_key = str(key)
            while normalized_key.startswith(("module.", "_orig_mod.")):
                normalized_key = normalized_key.split(".", 1)[1]
            state_dict[normalized_key] = value

        model = create_model(variant="base", upsample_unfold=spec.family == "zipdepth")
        model.load_state_dict(state_dict, strict=True)
        model.fuse_for_inference()
        self._eager_model = model.to(device=self.device, dtype=self.dtype).eval()
        self._model = self._eager_model
        if self.use_torch_compile:
            try:
                self._compiled_model = torch.compile(self._eager_model)
                self._model = self._compiled_model
                print("[ZipDepth] torch.compile enabled", flush=True)
            except Exception as exc:
                self._compile_fallback(exc)
        return self._model

    def _compile_fallback(self, exc: Exception) -> None:
        self._compiled_model = None
        self._model = self._eager_model
        if not self._compile_failure_logged:
            print(
                f"[ZipDepth] torch.compile failed; using eager PyTorch: {type(exc).__name__}: {exc}",
                flush=True,
            )
            self._compile_failure_logged = True

    def _run_depth_model(self, tensor: torch.Tensor):
        model = self.load()
        use_autocast = self.device.type == "cuda" and self.dtype == torch.float16
        try:
            with torch.inference_mode(), torch.autocast(
                device_type=self.device.type, enabled=use_autocast
            ):
                return model(tensor)
        except Exception as exc:
            if self._compiled_model is None:
                raise
            self._compile_fallback(exc)
            with torch.inference_mode(), torch.autocast(
                device_type=self.device.type, enabled=use_autocast
            ):
                return self._eager_model(tensor)


def _zipdepth_provider_for_config(config: DepthProviderConfig, device) -> ZipDepthProvider:
    return ZipDepthProvider(
        model_id=config.model_id,
        model_name=config.model_name,
        device=device,
        cache_dir=config.cache_dir,
        depth_resolution=config.depth_resolution,
        patch_size=config.patch_size,
        local_files_only=config.local_files_only,
        force_download=config.force_download,
        depth_upsample=config.depth_upsample,
        depth_upsample_edge_strength=config.depth_upsample_edge_strength,
        use_torch_compile=config.use_torch_compile,
    )


TorchDepthProvider = DistillAnyDepthBase518
GenericTorchDepthProvider = GenericAutoDepthProvider
InfiniDepthTorchProvider = InfiniDepthProvider


def _normalization_tensors_for_model(model_id: str, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    model_lower = model_id.lower()
    if _is_zipdepth_model(model_id) or "moge" in model_lower:
        mean_values = [0.0, 0.0, 0.0]
        std_values = [1.0, 1.0, 1.0]
    elif "depthpro" in model_lower or "flashdepth" in model_lower:
        # DepthPro v1 and DepthPro2 both follow the official ImageNet
        # normalization contract published with their image processors.
        mean_values = [0.485, 0.456, 0.406]
        std_values = [0.229, 0.224, 0.225]
    elif any(key in model_lower for key in ("zoedepth", "dpt")):
        mean_values = [0.5, 0.5, 0.5]
        std_values = [0.5, 0.5, 0.5]
    else:
        mean_values = [0.485, 0.456, 0.406]
        std_values = [0.229, 0.224, 0.225]
    mean = torch.tensor(mean_values, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(std_values, device=device, dtype=dtype).view(1, 3, 1, 1)
    return mean, std


def _extract_depth_output(output):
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


def _is_metric_model(model_id: str) -> bool:
    return _model_output_semantics(model_id) == "metric_z_depth"


def _postprocess_generic_depth(
    depth: torch.Tensor,
    model_id: str,
    *,
    validate: bool = True,
) -> torch.Tensor:
    return _postprocess_model_depth(depth, model_id, validate=validate)


def _prepare_accelerated_artifacts(
    cfg: DepthProviderConfig,
    *,
    build_trt: bool = False,
    input_size: tuple[int, int] | None = None,
):
    from .model_artifacts import prepare_model_artifacts

    cache_dir = Path(cfg.cache_dir) if cfg.cache_dir is not None else default_lab_cache_dir()
    model_dir = Path(cfg.onnx_path).parent if cfg.onnx_path is not None else None
    kwargs: dict[str, int] = {}
    if input_size is not None:
        kwargs["export_height"], kwargs["export_width"] = int(input_size[0]), int(input_size[1])
    result = prepare_model_artifacts(
        cfg.model_name
        if (
            (_is_zipdepth_model(cfg.model_id) and cfg.model_name.casefold() in {"zipdepth-base", "zipdepth-small"})
            or _is_native_family_model(cfg.model_name or cfg.model_id)
        )
        else cfg.model_id,
        cache_dir=cache_dir,
        model_dir=model_dir,
        local_files_only=cfg.local_files_only,
        force_download=cfg.force_download,
        download_if_missing=not cfg.local_files_only,
        onnx_dtype=cfg.onnx_dtype,
        export_onnx_if_missing=True,
        artifact_backend="tensorrt" if build_trt else "onnx",
        build_trt_if_missing=build_trt,
        force_rebuild_trt=cfg.force_rebuild,
        **kwargs,
    )
    return result


class AutoDepthProvider:
    """Lazy automatic depth provider with explicit fallback telemetry."""

    def __init__(self, config: DepthProviderConfig):
        self.config = config
        self._provider = None
        self._attempts: list[dict[str, str]] = []
        self._factories = None
        self._next_candidate = 0
        self.info = DepthProviderInfo(
            provider="auto",
            model_name=config.model_name,
            model_id=config.model_id,
            depth_resolution=config.depth_resolution,
            cache_dir=str(config.cache_dir or ""),
            load_mode="auto",
            depth_backend="auto",
            runtime="auto",
            execution_provider="automatic",
            output_device=str(config.device),
        )

    @property
    def attempts(self) -> tuple[dict[str, str], ...]:
        return tuple(dict(item) for item in self._attempts)

    def _device_type(self) -> str:
        try:
            return str(torch.device(self.config.device).type)
        except (TypeError, RuntimeError, ValueError):
            return "cpu"

    def _torch_provider(self, device: str | torch.device):
        cfg = self.config
        common = {
            "cache_dir": cfg.cache_dir,
            "local_files_only": cfg.local_files_only,
            "force_download": cfg.force_download,
            "use_torch_compile": cfg.use_torch_compile,
            "depth_upsample": cfg.depth_upsample,
            "depth_upsample_edge_strength": cfg.depth_upsample_edge_strength,
        }
        from .model_registry import ModelRegistry

        try:
            spec = ModelRegistry.default().get(cfg.model_name or cfg.model_id)
        except KeyError:
            spec = None
        if spec is not None and spec.family in {"depth-pro-2", "moge-3", "flashdepth"}:
            if torch.device(device).type == "mps" and cfg.use_coreml and os.name == "posix":
                from .providers.apple import create_coreml_family_provider

                return create_coreml_family_provider(
                    family=spec.family,
                    model_id=spec.model_id,
                    model_name=spec.name,
                    device=device,
                    depth_resolution=cfg.depth_resolution,
                    local_files_only=cfg.local_files_only,
                    force_download=cfg.force_download,
                    use_coreml=True,
                    recompile_coreml=cfg.recompile_coreml,
                    coreml_quantization=cfg.coreml_quantization,
                    coreml_compute_units=os.environ.get(
                        "D2S_COREML_COMPUTE_UNITS", "gpu"
                    ),
                    **{
                        key: value
                        for key, value in common.items()
                        if key not in {"local_files_only", "force_download"}
                    },
                )
            from .new_model_providers import create_family_provider

            return create_family_provider(
                family=spec.family,
                model_id=spec.model_id,
                model_name=spec.name,
                device=device,
                depth_resolution=cfg.depth_resolution,
                local_files_only=cfg.local_files_only,
                force_download=cfg.force_download,
                compat_profile=True,
                **{key: value for key, value in common.items() if key not in {"local_files_only", "force_download"}},
            )
        if _is_zipdepth_model(cfg.model_id):
            return _zipdepth_provider_for_config(cfg, device)
        if cfg.model_id != DISTILL_ANY_DEPTH_BASE_MODEL_ID:
            if _is_infinidepth_model(cfg.model_id):
                return InfiniDepthProvider(
                    model_id=cfg.model_id,
                    model_name=cfg.model_name,
                    device=device,
                    depth_resolution=cfg.depth_resolution,
                    **common,
                )
            return GenericAutoDepthProvider(
                model_id=cfg.model_id,
                model_name=cfg.model_name,
                device=device,
                depth_resolution=cfg.depth_resolution,
                patch_size=cfg.patch_size,
                **common,
            )
        return DistillAnyDepthBase518(device=device, **common)

    def _candidate_factories(self):
        if self._factories is not None:
            return self._factories
        cfg = self.config
        device_type = self._device_type()
        if cfg.gpu_only and device_type == "cpu":
            raise RuntimeError("GPU-only depth inference rejected CPU device selection")
        factories: list[tuple[str, Callable[[], Any]]] = []
        if device_type == "cuda" and not getattr(torch.version, "hip", None):
            from .providers.nvidia.tensorrt_native import NativeTensorRtDepthProvider

            factories.append((
                "原生 TensorRT",
                lambda: NativeTensorRtDepthProvider(
                    device=cfg.device,
                    cache_dir=cfg.cache_dir,
                    onnx_path=cfg.onnx_path,
                    onnx_dtype=cfg.onnx_dtype,
                    engine_path=cfg.engine_path,
                    local_files_only=cfg.local_files_only,
                    force_download=cfg.force_download,
                    model_id=cfg.model_id,
                    model_name=cfg.model_name,
                    depth_resolution=cfg.depth_resolution,
                    build_engine=cfg.build_engine,
                    force_rebuild=cfg.force_rebuild,
                    use_cuda_graph=cfg.use_cuda_graph,
                    profile_sync=cfg.profile_sync,
                    execution_slot_count=cfg.execution_slot_count,
                    depth_upsample=cfg.depth_upsample,
                    depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                ),
            ))
            factories.append(("PyTorch CUDA", lambda: self._torch_provider(cfg.device)))
        elif device_type == "cuda" and getattr(torch.version, "hip", None):
            from .providers.amd import (
                create_migraphx_rocm_provider,
                create_pytorch_rocm_provider,
                is_migraphx_available,
            )

            if is_migraphx_available():
                factories.append((
                    "MIGraphX ROCm",
                    lambda: create_migraphx_rocm_provider(
                        model_id=cfg.model_id,
                        model_name=cfg.model_name,
                        device=cfg.device,
                        cache_dir=cfg.cache_dir,
                        onnx_path=cfg.onnx_path,
                        graph_path=cfg.engine_path,
                        build_graph=cfg.build_engine,
                        force_rebuild=cfg.force_rebuild,
                        local_files_only=cfg.local_files_only,
                        force_download=cfg.force_download,
                        allow_pytorch_fallback=False,
                        depth_resolution=cfg.depth_resolution,
                        patch_size=cfg.patch_size,
                        depth_upsample=cfg.depth_upsample,
                        depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                        use_torch_compile=cfg.use_torch_compile,
                    ),
                ))
            factories.append((
                "PyTorch ROCm",
                lambda: self._torch_provider(cfg.device)
                if _is_zipdepth_model(cfg.model_id) or _is_native_family_model(cfg.model_name or cfg.model_id)
                else create_pytorch_rocm_provider(
                    model_id=cfg.model_id,
                    model_name=cfg.model_name,
                    device=cfg.device,
                    cache_dir=cfg.cache_dir,
                    depth_resolution=cfg.depth_resolution,
                    patch_size=cfg.patch_size,
                    local_files_only=cfg.local_files_only,
                    force_download=cfg.force_download,
                    depth_upsample=cfg.depth_upsample,
                    depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                ),
            ))
        elif device_type == "privateuseone" and os.name == "nt":
            from .providers.directml import create_directml_provider

            factories.append((
                "DirectML",
                lambda: self._torch_provider(cfg.device) if _is_zipdepth_model(cfg.model_id) else create_directml_provider(
                    model_id=cfg.model_id,
                    model_name=cfg.model_name,
                    device=cfg.device,
                    cache_dir=cfg.cache_dir,
                    depth_resolution=cfg.depth_resolution,
                    patch_size=cfg.patch_size,
                    local_files_only=cfg.local_files_only,
                    force_download=cfg.force_download,
                    depth_upsample=cfg.depth_upsample,
                    depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                ),
            ))
        elif device_type == "xpu":
            from .providers.intel import create_pytorch_xpu_provider

            factories.append((
                "PyTorch XPU",
                lambda: self._torch_provider(cfg.device)
                if _is_zipdepth_model(cfg.model_id) or _is_native_family_model(cfg.model_name or cfg.model_id)
                else create_pytorch_xpu_provider(
                    model_id=cfg.model_id,
                    model_name=cfg.model_name,
                    device=cfg.device,
                    cache_dir=cfg.cache_dir,
                    depth_resolution=cfg.depth_resolution,
                    patch_size=cfg.patch_size,
                    local_files_only=cfg.local_files_only,
                    force_download=cfg.force_download,
                    depth_upsample=cfg.depth_upsample,
                    depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                ),
            ))
        elif device_type == "mps":
            from .providers.apple import create_pytorch_mps_provider

            factories.append((
                "PyTorch MPS",
                lambda: self._torch_provider(cfg.device)
                if _is_native_family_model(cfg.model_name or cfg.model_id)
                else create_pytorch_mps_provider(
                    model_id=cfg.model_id,
                    model_name=cfg.model_name,
                    device=cfg.device,
                    cache_dir=cfg.cache_dir,
                    depth_resolution=cfg.depth_resolution,
                    patch_size=cfg.patch_size,
                    local_files_only=cfg.local_files_only,
                    force_download=cfg.force_download,
                    depth_upsample=cfg.depth_upsample,
                    depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                    use_coreml=cfg.use_coreml,
                    recompile_coreml=cfg.recompile_coreml,
                    coreml_quantization=cfg.coreml_quantization,
                    use_torch_compile=cfg.use_torch_compile,
                ),
            ))
        if os.name == "nt":
            from .providers.directml import create_directml_provider, is_directml_available

            if is_directml_available() and not any(name == "DirectML" for name, _ in factories):
                factories.append((
                    "DirectML",
                    lambda: self._torch_provider(cfg.device)
                    if _is_zipdepth_model(cfg.model_id) or _is_native_family_model(cfg.model_name or cfg.model_id)
                    else create_directml_provider(
                        model_id=cfg.model_id,
                        model_name=cfg.model_name,
                        cache_dir=cfg.cache_dir,
                        depth_resolution=cfg.depth_resolution,
                        patch_size=cfg.patch_size,
                        local_files_only=cfg.local_files_only,
                        force_download=cfg.force_download,
                        depth_upsample=cfg.depth_upsample,
                        depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                    ),
                ))
        if device_type == "cpu" or not _is_native_family_model(cfg.model_name or cfg.model_id):
            if not cfg.gpu_only and (device_type == "cpu" or cfg.allow_pytorch_fallback):
                factories.append(("CPU", lambda: self._torch_provider("cpu")))
        self._factories = factories
        return factories

    def _activate_next(self) -> Any:
        if self._provider is not None:
            return self._provider
        factories = self._candidate_factories()
        last_error = None
        while self._next_candidate < len(factories):
            name, factory = factories[self._next_candidate]
            self._next_candidate += 1
            try:
                provider = factory()
                load = getattr(provider, "load", None)
                if callable(load):
                    load()
                self._provider = provider
                fallback_reason = "; ".join(
                    f"{item['backend']}: {item['reason']}" for item in self._attempts
                ) or None
                self.info = replace(provider.info, fallback_reason=fallback_reason)
                print(
                    f"[DepthBackend] selected={name} attempts={len(self._attempts)}",
                    flush=True,
                )
                return provider
            except Exception as exc:
                last_error = exc
                reason = f"{type(exc).__name__}: {exc}"
                self._attempts.append({
                    "backend": name,
                    "status": "failed",
                    "reason": reason,
                })
                print(f"[DepthBackend] fallback={name} reason={reason}", flush=True)
        raise RuntimeError(
            "No depth inference backend is available: "
            + "; ".join(
                f"{item['backend']}={item['reason']}" for item in self._attempts
            )
        ) from last_error

    def load(self):
        provider = self._activate_next()
        load = getattr(provider, "load", None)
        return load() if callable(load) else None

    def predict_profile(self, rgb: torch.Tensor) -> DepthProfileResult:
        provider = self._activate_next()
        try:
            result = provider.predict_profile(rgb)
        except Exception as exc:
            close = getattr(provider, "close", None)
            if callable(close):
                close()
            self._provider = None
            self._attempts.append({
                "backend": str(getattr(provider.info, "depth_backend", type(provider).__name__)),
                "status": "failed",
                "reason": f"{type(exc).__name__}: {exc}",
            })
            print(
                f"[DepthBackend] active provider failed; retrying chain: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            provider = self._activate_next()
            result = provider.predict_profile(rgb)
        self.info = replace(
            provider.info,
            fallback_reason=(
                "; ".join(
                    f"{item['backend']}: {item['reason']}" for item in self._attempts
                ) or None
            ),
        )
        return result

    def predict(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.predict_profile(rgb).depth

    def native_io_ready_for_frame(self, width: int, height: int) -> bool:
        """Forward the optional macOS native bridge capability to the active provider."""
        provider = self._activate_next()
        checker = getattr(provider, "native_io_ready_for_frame", None)
        if not callable(checker):
            return False
        return bool(checker(int(width), int(height)))

    def predict_profile_native(
        self, rgb: torch.Tensor, pixel_buffer: Any, frame_id: int
    ) -> DepthProfileResult | None:
        """Forward native capture inference without changing fallback behavior."""
        provider = self._activate_next()
        predict = getattr(provider, "predict_profile_native", None)
        if not callable(predict):
            if not getattr(self, "_native_io_missing_logged", False):
                self._native_io_missing_logged = True
                print(
                    f"[CoreMLNativeIO] active provider has no native method: {type(provider).__name__}",
                    flush=True,
                )
            return None
        result = predict(rgb, pixel_buffer, int(frame_id))
        self.info = replace(provider.info, fallback_reason=(
            "; ".join(
                f"{item['backend']}: {item['reason']}" for item in self._attempts
            ) or None
        ))
        return result

    def close(self) -> None:
        if self._provider is not None:
            close = getattr(self._provider, "close", None)
            if callable(close):
                close()
        self._provider = None


class PrecisionFallbackProvider:
    """Use a quantized provider when healthy and retry once in a safe precision."""

    def __init__(
        self,
        primary,
        fallback_factory: Callable[[], Any],
        *,
        primary_precision: str | None = None,
        fallback_precision: str = "fp16",
    ) -> None:
        self._active = primary
        self._fallback_factory = fallback_factory
        self._fallback_reason: str | None = None
        self._primary_precision = primary_precision or str(
            getattr(primary, "precision", "quantized")
        )
        self._fallback_precision = fallback_precision
        self._self_validation_attempted = False
        self._validation_trusted = False

    @property
    def info(self):
        return getattr(self._active, "info", None)

    def _install_fallback(self, fallback, reason: str) -> None:
        if self._fallback_reason == reason:
            return
        self._fallback_reason = reason
        close = getattr(self._active, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        self._active = fallback
        info = getattr(self._active, "info", None)
        if info is not None and hasattr(info, "fallback_reason"):
            try:
                self._active.info = replace(info, fallback_reason=reason)
            except TypeError:
                setattr(info, "fallback_reason", reason)
        print(f"[DepthBackend] {reason}", flush=True)

    def _activate_fallback(self, exc: Exception) -> None:
        reason = (
            f"{self._primary_precision.upper()} fallback to "
            f"{self._fallback_precision.upper()}: {type(exc).__name__}: {exc}"
        )
        self._install_fallback(self._fallback_factory(), reason)

    def _call(self, name: str, *args, **kwargs):
        try:
            return getattr(self._active, name)(*args, **kwargs)
        except Exception as exc:
            if self._fallback_reason is not None:
                raise
            self._activate_fallback(exc)
            return getattr(self._active, name)(*args, **kwargs)

    def load(self):
        active_precision = self._primary_precision
        if active_precision in QUANTIZED_PRECISIONS:
            from .depth_quantization import load_validation_sidecar

            artifact_path = getattr(self._active, "engine_path", None) or getattr(
                self._active, "graph_path", None
            )
            validation = load_validation_sidecar(
                Path(str(artifact_path) + ".validation.json")
                if artifact_path is not None
                else None
            )
            if validation is not None and validation.get("accepted") is True:
                self._validation_trusted = True
            if validation is not None and validation.get("accepted") is False:
                reason = validation.get("reason") or (
                    f"{str(active_precision).upper()} validation gate rejected this artifact"
                )
                self._activate_fallback(RuntimeError(str(reason)))
        load = getattr(self._active, "load", None)
        if callable(load):
            return self._call("load")
        return self._active

    def predict_profile(self, rgb: torch.Tensor) -> DepthProfileResult:
        active_precision = self._primary_precision
        needs_self_validation = (
            active_precision in QUANTIZED_PRECISIONS
            and self._fallback_reason is None
            and not self._validation_trusted
            and not self._self_validation_attempted
        )
        if not needs_self_validation:
            return self._call("predict_profile", rgb)

        self._self_validation_attempted = True
        try:
            primary_result = getattr(self._active, "predict_profile")(rgb)
        except Exception as exc:
            if self._fallback_reason is not None:
                raise
            self._activate_fallback(exc)
            return getattr(self._active, "predict_profile")(rgb)

        fallback = None
        fallback_result = None
        try:
            fallback = self._fallback_factory()
            fallback_result = fallback.predict_profile(rgb)
            from .depth_quantization import compare_depth_maps, depth_image_stats, detail_noise_limit

            primary_stats = depth_image_stats(primary_result.depth)
            fallback_stats = depth_image_stats(fallback_result.depth)
            comparison = compare_depth_maps(
                fallback_result.depth,
                primary_result.depth,
                max_detail_noise_ratio=detail_noise_limit(active_precision),
            )
            valid = (
                fallback_stats.finite
                and fallback_stats.zero_count == 0
                and primary_stats.finite
                and primary_stats.zero_count == 0
                and comparison.production_quality_pass
            )
        except Exception as exc:
            reason = (
                f"{str(active_precision).upper()} self-validation could not complete safely: "
                f"{type(exc).__name__}: {exc}"
            )
            if fallback is None:
                raise RuntimeError(reason) from exc
            self._install_fallback(fallback, reason)
            if fallback_result is not None:
                return fallback_result
            return fallback.predict_profile(rgb)

        if not valid:
            reason = (
                f"{str(active_precision).upper()} self-validation failed: "
                f"Spearman={comparison.spearman:.4f}, "
                f"NMAE={comparison.normalized_mae:.4f}, "
                f"boundaryF1={comparison.boundary_f1:.4f}, "
                f"noise={comparison.detail_noise_ratio:.4f}; "
                f"falling back to {self._fallback_precision.upper()}"
            )
            self._install_fallback(fallback, reason)
            return fallback_result

        close = getattr(fallback, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        self._validation_trusted = True
        return primary_result

    def predict(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.predict_profile(rgb).depth

    def close(self) -> None:
        close = getattr(self._active, "close", None)
        if callable(close):
            close()
        self._active = None

    def __getattr__(self, name: str):
        return getattr(self._active, name)


class GpuOnlyProvider:
    """Reject CPU inference results while delegating to a GPU provider."""

    def __init__(self, provider: Any, config: DepthProviderConfig) -> None:
        self._provider = provider
        self._config = config
        self._requested_precision = config.precision
        info = getattr(provider, "info", None)
        if info is not None and hasattr(info, "requested_precision"):
            try:
                provider.info = replace(
                    info,
                    requested_precision=config.precision,
                    executed_precision=_executed_precision(info, config.precision),
                    gpu_only=True,
                )
            except (TypeError, AttributeError):
                pass

    @property
    def info(self):
        return getattr(self._provider, "info", None)

    def load(self):
        load = getattr(self._provider, "load", None)
        return load() if callable(load) else None

    def _validate_result(self, result: Any) -> Any:
        depth = getattr(result, "depth", None)
        device = getattr(depth, "device", None)
        device_type = str(getattr(device, "type", "")).casefold()
        if device_type == "cpu":
            info = self.info
            reason = "GPU-only inference rejected a CPU depth result"
            if info is not None and hasattr(info, "cpu_fallback_rejected"):
                try:
                    self._provider.info = replace(
                        info,
                        gpu_only=True,
                        cpu_fallback_rejected=True,
                        fallback_reason=reason,
                    )
                except (TypeError, AttributeError):
                    pass
            raise RuntimeError(reason)
        return result

    def predict_profile(self, rgb: torch.Tensor) -> DepthProfileResult:
        return self._validate_result(self._provider.predict_profile(rgb))

    def predict(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.predict_profile(rgb).depth

    def close(self) -> None:
        close = getattr(self._provider, "close", None)
        if callable(close):
            close()

    def __getattr__(self, name: str):
        return getattr(self._provider, name)


def _executed_precision(info: Any, requested: PrecisionMode) -> PrecisionMode:
    runtime = str(getattr(info, "runtime", "") or "").casefold()
    for mode in ("nvfp4", "mxfp4", "int4", "fp8", "int8", "fp16", "fp32"):
        if mode in runtime:
            return mode
    return requested


_PRECISION_FALLBACK_CANDIDATES: dict[PrecisionMode, tuple[PrecisionMode, ...]] = {
    "int4": ("int8", "fp8", "fp16"),
    "nvfp4": ("fp8", "fp16"),
    "int8": ("fp8", "fp16"),
    "fp8": ("fp16",),
}


def _precision_capability_backend(cfg: DepthProviderConfig) -> str:
    backend = str(cfg.backend).casefold()
    if cfg.prefer_native_tensorrt or backend in {
        "tensorrt_native",
        "native_tensorrt",
        "tensorrt_native_graph",
    }:
        return "tensorrt_native"
    if backend in {"migraphx_rocm", "rocm_migraphx", "migraphx"}:
        return "migraphx_rocm"
    return backend


def _precision_fallback_ladder(
    cfg: DepthProviderConfig,
    device: torch.device,
) -> tuple[PrecisionMode, ...]:
    """Return only lower precision levels supported by hardware and runtime."""

    candidates = _PRECISION_FALLBACK_CANDIDATES.get(cfg.precision, ())
    if not candidates:
        return ()

    hardware: set[PrecisionMode] = set(candidates)
    available: set[PrecisionMode] = set(candidates)
    is_gpu = True
    try:
        from .gpu_capabilities import detect_gpu_profile, precision_capabilities

        profile = detect_gpu_profile(device)
        hardware = set(profile.hardware_precisions)
        available = set(hardware)
        is_gpu = profile.vendor != "cpu"
        if is_gpu:
            capabilities = precision_capabilities(
                profile,
                backend=_precision_capability_backend(cfg),
                model_name=cfg.model_name,
                long_edge=cfg.depth_resolution,
            )
            available = {capability.mode for capability in capabilities if capability.available}
    except Exception as exc:  # noqa: BLE001 - capability probing must fail closed to FP16
        print(
            f"[DepthBackend] precision capability probe failed; using FP16 fallback: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return ("fp16",) if "fp16" in candidates else ()

    ladder = tuple(
        mode
        for mode in candidates
        if mode == "fp16" or (mode in hardware and mode in available)
    )
    if "fp16" in candidates and "fp16" not in ladder and is_gpu:
        ladder += ("fp16",)
    return ladder


def _wrap_gpu_only(provider: Any, cfg: DepthProviderConfig) -> Any:
    return GpuOnlyProvider(provider, cfg) if cfg.gpu_only else provider


def _preferred_fallback_precision(
    cfg: DepthProviderConfig,
    device: torch.device,
) -> PrecisionMode:
    """Return the next safe precision in the accelerated fallback ladder."""

    if cfg.precision not in QUANTIZED_PRECISIONS:
        return "fp16"
    ladder = _precision_fallback_ladder(cfg, device)
    return ladder[0] if ladder else "fp16"


def create_depth_provider(config: DepthProviderConfig | dict[str, Any] | None = None):
    cfg = config if isinstance(config, DepthProviderConfig) else DepthProviderConfig(**(config or {}))
    backend = cfg.backend
    device = torch.device(cfg.device)
    if backend == "distill_base_nvidia" and device.type == "mps":
        # The provider config's legacy NVIDIA default must not override an
        # explicitly requested Apple device.
        backend = "pytorch_mps"

    if cfg.gpu_only and device.type == "cpu":
        raise RuntimeError("GPU-only depth inference requires a GPU compute device; CPU fallback is disabled")

    if backend in {"auto", "automatic", "nvidia_auto"}:
        return _wrap_gpu_only(AutoDepthProvider(cfg), cfg)

    if backend in {"migraphx_rocm", "rocm_migraphx", "migraphx"}:
        from .providers.amd import create_migraphx_rocm_provider

        provider = create_migraphx_rocm_provider(
            model_id=cfg.model_id,
            model_name=cfg.model_name,
            device=device,
            cache_dir=cfg.cache_dir,
            onnx_path=cfg.onnx_path,
            graph_path=cfg.engine_path,
            precision=cfg.precision,
            calibration_dir=cfg.calibration_dir,
            build_graph=cfg.build_engine,
            force_rebuild=cfg.force_rebuild,
            local_files_only=cfg.local_files_only,
            force_download=cfg.force_download,
            allow_pytorch_fallback=cfg.allow_pytorch_fallback and not cfg.gpu_only,
            depth_resolution=cfg.depth_resolution,
            patch_size=cfg.patch_size,
            depth_upsample=cfg.depth_upsample,
            depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
            use_torch_compile=cfg.use_torch_compile,
        )
        provider.profile_sync = bool(cfg.profile_sync)
        if cfg.precision in QUANTIZED_PRECISIONS and cfg.allow_precision_fallback:
            fallback_precision = _preferred_fallback_precision(cfg, device)
            fallback_cfg = replace(
                cfg,
                precision=fallback_precision,
                onnx_dtype="fp32" if fallback_precision == "fp8" else "fp16",
                engine_path=None,
                build_engine=True,
                allow_precision_fallback=True,
            )
            return _wrap_gpu_only(
                PrecisionFallbackProvider(
                    provider,
                    lambda: create_depth_provider(fallback_cfg),
                    primary_precision=cfg.precision,
                    fallback_precision=fallback_precision,
                ),
                cfg,
            )
        return _wrap_gpu_only(provider, cfg)

    if backend in {"pytorch_rocm", "rocm", "amd_rocm"}:
        if _is_zipdepth_model(cfg.model_id):
            return _wrap_gpu_only(_zipdepth_provider_for_config(cfg, device), cfg)
        if _is_native_family_model(cfg.model_name or cfg.model_id):
            return _wrap_gpu_only(AutoDepthProvider(cfg)._torch_provider(device), cfg)
        from .providers.amd import create_pytorch_rocm_provider

        return _wrap_gpu_only(
            create_pytorch_rocm_provider(
            model_id=cfg.model_id,
            model_name=cfg.model_name,
            device=device,
            cache_dir=cfg.cache_dir,
            depth_resolution=cfg.depth_resolution,
            patch_size=cfg.patch_size,
            local_files_only=cfg.local_files_only,
            force_download=cfg.force_download,
            use_torch_compile=cfg.use_torch_compile,
            depth_upsample=cfg.depth_upsample,
            depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
        ),
            cfg,
        )

    if backend in {"pytorch_xpu", "xpu", "intel_xpu"}:
        if _is_zipdepth_model(cfg.model_id):
            return _wrap_gpu_only(_zipdepth_provider_for_config(cfg, device), cfg)
        from .providers.intel import create_pytorch_xpu_provider

        return _wrap_gpu_only(
            create_pytorch_xpu_provider(
                model_id=cfg.model_id,
                model_name=cfg.model_name,
                device=device,
                cache_dir=cfg.cache_dir,
                depth_resolution=cfg.depth_resolution,
                patch_size=cfg.patch_size,
                local_files_only=cfg.local_files_only,
                force_download=cfg.force_download,
                depth_upsample=cfg.depth_upsample,
                depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
            ),
            cfg,
        )

    if backend in {"directml", "pytorch_directml", "dml"}:
        if _is_zipdepth_model(cfg.model_id):
            return _wrap_gpu_only(_zipdepth_provider_for_config(cfg, device), cfg)
        from .providers.directml import create_directml_provider

        return _wrap_gpu_only(
            create_directml_provider(
                model_id=cfg.model_id,
                model_name=cfg.model_name,
                device=cfg.device,
                cache_dir=cfg.cache_dir,
                depth_resolution=cfg.depth_resolution,
                patch_size=cfg.patch_size,
                local_files_only=cfg.local_files_only,
                force_download=cfg.force_download,
                depth_upsample=cfg.depth_upsample,
                depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
            ),
            cfg,
        )

    if backend in {"pytorch_mps", "mps", "apple_mps"}:
        if _is_native_family_model(cfg.model_name or cfg.model_id):
            return _wrap_gpu_only(AutoDepthProvider(cfg)._torch_provider(device), cfg)
        from .providers.apple import create_pytorch_mps_provider

        return _wrap_gpu_only(
            create_pytorch_mps_provider(
                model_id=cfg.model_id,
                model_name=cfg.model_name,
                device=device,
                cache_dir=cfg.cache_dir,
                depth_resolution=cfg.depth_resolution,
                patch_size=cfg.patch_size,
                local_files_only=cfg.local_files_only,
                force_download=cfg.force_download,
                depth_upsample=cfg.depth_upsample,
                depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                use_coreml=cfg.use_coreml,
                recompile_coreml=cfg.recompile_coreml,
                coreml_quantization=cfg.coreml_quantization,
                use_torch_compile=cfg.use_torch_compile,
            ),
            cfg,
        )

    if (
        backend in {"tensorrt_native", "native_tensorrt", "tensorrt_native_graph"}
        or (backend in {"distill_base_nvidia", "nvidia_chain"} and cfg.prefer_native_tensorrt)
    ) and device.type == "cuda":
        from .providers.nvidia.tensorrt_native import NativeTensorRtDepthProvider

        provider = NativeTensorRtDepthProvider(
            device=device,
            cache_dir=cfg.cache_dir,
            onnx_path=cfg.onnx_path,
            onnx_dtype=cfg.onnx_dtype,
            precision=cfg.precision,
            calibration_dir=cfg.calibration_dir,
            engine_path=cfg.engine_path,
            local_files_only=cfg.local_files_only,
            force_download=cfg.force_download,
            model_id=cfg.model_id,
            model_name=cfg.model_name,
            depth_resolution=cfg.depth_resolution,
            build_engine=cfg.build_engine,
            force_rebuild=cfg.force_rebuild,
            use_cuda_graph=cfg.use_cuda_graph or backend == "tensorrt_native_graph",
            profile_sync=cfg.profile_sync,
            execution_slot_count=cfg.execution_slot_count,
            depth_upsample=cfg.depth_upsample,
            depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
        )
        if cfg.precision in QUANTIZED_PRECISIONS and cfg.allow_precision_fallback:
            fallback_precision = _preferred_fallback_precision(cfg, device)
            fallback_cfg = replace(
                cfg,
                precision=fallback_precision,
                onnx_dtype="fp32" if fallback_precision == "fp8" else "fp16",
                engine_path=None,
                build_engine=True,
                allow_precision_fallback=True,
            )
            return _wrap_gpu_only(
                PrecisionFallbackProvider(
                    provider,
                    lambda: create_depth_provider(fallback_cfg),
                    primary_precision=cfg.precision,
                    fallback_precision=fallback_precision,
                ),
                cfg,
            )
        return _wrap_gpu_only(provider, cfg)

    ort_available = _onnxruntime_available()

    if (
        backend in {"onnx_cuda", "onnx_cuda_iobinding"}
        and not ort_available
        and not cfg.allow_pytorch_fallback
    ):
        raise RuntimeError("ONNX Runtime is not installed; ONNX CUDA depth provider is unavailable")

    gpu_only_backends = {
        "tensorrt_native",
        "tensorrt_ort",
        "onnx_cuda",
        "onnx_cuda_iobinding",
        "migraphx_rocm",
        "pytorch_cuda",
        "pytorch_rocm",
    }
    if cfg.gpu_only and backend in gpu_only_backends and device.type != "cuda":
        raise RuntimeError(f"GPU-only depth inference rejected device={device} for backend={backend}")

    if (
        backend in {"distill_base_nvidia", "nvidia_chain", "tensorrt", "tensorrt_ort"}
        and cfg.prefer_tensorrt
        and device.type == "cuda"
    ):
        if not ort_available:
            if cfg.require_tensorrt or not cfg.allow_pytorch_fallback:
                raise RuntimeError("ONNX Runtime is not installed; TensorRT ORT depth provider is unavailable")
        else:
            from .providers.nvidia.tensorrt_ort import TensorRtOrtDepthProvider

            return _wrap_gpu_only(
                TensorRtOrtDepthProvider(
                    device=device,
                    cache_dir=cfg.cache_dir,
                    onnx_path=cfg.onnx_path,
                    onnx_dtype=cfg.onnx_dtype,
                    trt_cache_dir=cfg.trt_cache_dir,
                    local_files_only=cfg.local_files_only,
                    force_download=cfg.force_download,
                    model_id=cfg.model_id,
                    model_name=cfg.model_name,
                    depth_resolution=cfg.depth_resolution,
                    depth_upsample=cfg.depth_upsample,
                    depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                ),
                cfg,
            )

    if (
        backend in {"distill_base_nvidia", "nvidia_chain", "onnx_cuda", "onnx_cuda_iobinding"}
        and cfg.prefer_onnx
        and device.type == "cuda"
    ):
        if not ort_available:
            if not cfg.allow_pytorch_fallback:
                raise RuntimeError("ONNX Runtime is not installed; ONNX CUDA depth provider is unavailable")
        else:
            from .providers.nvidia.onnx_cuda import OnnxCudaDepthProvider

            return _wrap_gpu_only(
                OnnxCudaDepthProvider(
                    device=device,
                    cache_dir=cfg.cache_dir,
                    onnx_path=cfg.onnx_path,
                    onnx_dtype=cfg.onnx_dtype,
                    model_id=cfg.model_id,
                    model_name=cfg.model_name,
                    depth_resolution=cfg.depth_resolution,
                    use_iobinding=cfg.use_iobinding,
                    use_dlpack=cfg.use_dlpack,
                    local_files_only=cfg.local_files_only,
                    force_download=cfg.force_download,
                    depth_upsample=cfg.depth_upsample,
                    depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                ),
                cfg,
            )

    if backend in {"distill_base_518", "distill_base_nvidia", "nvidia_chain", "tensorrt", "tensorrt_ort", "onnx_cuda", "onnx_cuda_iobinding", "pytorch_cuda", "pytorch"}:
        if device.type == "mps":
            from .providers.apple import create_pytorch_mps_provider

            return _wrap_gpu_only(
                create_pytorch_mps_provider(
                    model_id=cfg.model_id,
                    model_name=cfg.model_name,
                    device=device,
                    cache_dir=cfg.cache_dir,
                    depth_resolution=cfg.depth_resolution,
                    patch_size=cfg.patch_size,
                    local_files_only=cfg.local_files_only,
                    force_download=cfg.force_download,
                    depth_upsample=cfg.depth_upsample,
                    depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                    use_coreml=cfg.use_coreml,
                    recompile_coreml=cfg.recompile_coreml,
                    coreml_quantization=cfg.coreml_quantization,
                    use_torch_compile=cfg.use_torch_compile,
                ),
                cfg,
            )
        if _is_zipdepth_model(cfg.model_id):
            return _wrap_gpu_only(_zipdepth_provider_for_config(cfg, device), cfg)
        if _is_native_family_model(cfg.model_name or cfg.model_id):
            return _wrap_gpu_only(AutoDepthProvider(cfg)._torch_provider(device), cfg)
        if cfg.model_id != DISTILL_ANY_DEPTH_BASE_MODEL_ID:
            if _is_infinidepth_model(cfg.model_id):
                return _wrap_gpu_only(
                    InfiniDepthProvider(
                        model_id=cfg.model_id,
                        model_name=cfg.model_name,
                        device=device,
                        cache_dir=cfg.cache_dir,
                        depth_resolution=cfg.depth_resolution,
                        local_files_only=cfg.local_files_only,
                        force_download=cfg.force_download,
                        depth_upsample=cfg.depth_upsample,
                        depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                    ),
                    cfg,
                )
            return _wrap_gpu_only(
                GenericAutoDepthProvider(
                    model_id=cfg.model_id,
                    model_name=cfg.model_name,
                    device=device,
                    cache_dir=cfg.cache_dir,
                    depth_resolution=cfg.depth_resolution,
                    patch_size=cfg.patch_size,
                    local_files_only=cfg.local_files_only,
                    force_download=cfg.force_download,
                    use_torch_compile=cfg.use_torch_compile,
                    depth_upsample=cfg.depth_upsample,
                    depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
                ),
                cfg,
            )
        return _wrap_gpu_only(
            DistillAnyDepthBase518(
                device=device,
                cache_dir=cfg.cache_dir,
                local_files_only=cfg.local_files_only,
                force_download=cfg.force_download,
                use_torch_compile=cfg.use_torch_compile,
                depth_upsample=cfg.depth_upsample,
                depth_upsample_edge_strength=cfg.depth_upsample_edge_strength,
            ),
            cfg,
        )

    raise ValueError(f"unknown depth backend: {backend}")


def estimate_depth(
    rgb: torch.Tensor,
    config: DepthProviderConfig | dict[str, Any] | None = None,
) -> tuple[torch.Tensor, DepthProviderInfo]:
    provider = create_depth_provider(config)
    depth = provider.predict(rgb)
    return depth, provider.info


def estimate_distill_any_depth_base_518(
    rgb: torch.Tensor,
    *,
    device: str | torch.device = "cuda",
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    force_download: bool = False,
) -> tuple[torch.Tensor, DepthProviderInfo]:
    provider = DistillAnyDepthBase518(
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        force_download=force_download,
    )
    return provider.predict(rgb), provider.info
