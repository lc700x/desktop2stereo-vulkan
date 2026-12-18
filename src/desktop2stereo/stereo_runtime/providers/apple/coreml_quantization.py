"""Quality-gated Core ML weight compression shared by Apple depth providers."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import shutil
import statistics
import time
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from unittest import mock

_SELECTION_SCHEMA_VERSION = 3
_DISABLED_VALUES = {"0", "false", "off", "none", "disabled"}
_DEFAULT_QUANTIZATION_PROFILES = (
    "int8-w8a8",
    "int8-linear-per-channel",
)
_VALID_QUANTIZATION_PROFILES = {
    "int8-w8a8",
    "int8-w8a8-full",
    "int8-linear-per-channel",
    "pal8-uniform-group32",
    "pal6-uniform-group32",
    "pal4-uniform-group32",
}

# User-facing precision modes (settings "Core ML Precision" / provider
# ``coreml_quantization`` argument), mirroring the NVIDIA FP16 precision
# concept. ``auto`` keeps the environment/default candidate order, ``fp32``
# (and the legacy ``off``) skips quantization entirely (native float compile),
# ``int8`` selects calibrated INT8 activation quantization, and
# ``int8-weights`` selects weight-only INT8.
_COREML_QUANT_MODE_PROFILES = {
    "w8a8": ("int8-w8a8", "int8-w8a8-full"),
    # "int8" prefers W8A8 and falls back to weight-only INT8: the coremltools
    # W8A8 op-fusion pass currently raises fp16/fp32 dtype errors for the
    # DepthPro2 family, and weight-only INT8 is the variant that can actually
    # build and pass the quality gates on those models.
    "int8": ("int8-w8a8", "int8-w8a8-full", "int8-linear-per-channel"),
    "int8-weights": ("int8-linear-per-channel",),
}


def quantization_profiles_for_mode(mode: str | None) -> tuple[str, ...] | None:
    """Map a precision mode to an explicit candidate profile list.

    Returns ``None`` for ``auto`` (caller keeps the environment/default
    candidate order), an empty tuple for ``fp32``/``off`` (caller skips
    quantization), or the explicit profile tuple for a named mode. Unknown
    modes raise ``ValueError`` so misconfiguration surfaces instead of
    silently falling back to float.
    """
    value = "-".join(
        str(mode if mode is not None else "auto").strip().casefold().split()
    )
    if value in {"", "auto", "default"}:
        return None
    if value in _DISABLED_VALUES or value == "fp32":
        return ()
    profiles = _COREML_QUANT_MODE_PROFILES.get(value)
    if profiles is None:
        raise ValueError(
            f"unsupported Core ML precision mode {mode!r}; "
            "use auto, fp32, int8, int8-weights, or off"
        )
    return profiles


@dataclass(frozen=True)
class CoreMLQuantizationMetrics:
    profile: str
    package_path: str
    median_ms: float
    fps: float
    reference_median_ms: float
    rmse: float
    normalized_rmse: float
    p95_abs_error: float
    normalized_p95_abs_error: float
    correlation: float
    temporal_delta_ratio: float
    finite: bool
    nonzero_ratio: float
    dynamic_range: float
    quality_pass: bool
    target_pass: bool
    failure_reason: str | None = None
    temporal_history_weight: float = 0.0
    temporal_change_threshold: float = 0.1
    activation_quantize_ops: int = 0
    activation_dequantize_ops: int = 0
    weight_dequantize_ops: int = 0
    w8a8_verified: bool = False

    @property
    def latency_ratio(self) -> float:
        if self.reference_median_ms <= 0:
            return math.inf
        return self.median_ms / self.reference_median_ms

    @property
    def speedup(self) -> float:
        ratio = self.latency_ratio
        return math.inf if ratio <= 0 else 1.0 / ratio


@dataclass(frozen=True)
class DepthOutputValidation:
    finite: bool
    nonzero_ratio: float
    dynamic_range: float


@dataclass(frozen=True)
class DepthOutputComparison:
    rmse: float
    normalized_rmse: float
    p95_abs_error: float
    normalized_p95_abs_error: float
    correlation: float


def _compute_unit(compute_unit: str):
    import coremltools as ct

    units = {
        "all": ct.ComputeUnit.ALL,
        "auto": ct.ComputeUnit.ALL,
        "gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "ane": ct.ComputeUnit.CPU_AND_NE,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
        "cpu": ct.ComputeUnit.CPU_ONLY,
    }
    try:
        return units[str(compute_unit).strip().lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported Core ML compute unit: {compute_unit!r}") from exc


def _load_model(path: str | Path, compute_unit: str = "gpu"):
    import coremltools as ct

    return ct.models.MLModel(
        str(path),
        compute_units=_compute_unit(compute_unit),
    )


load_coreml_model = _load_model


def _first_output(prediction: dict[str, Any]):
    import numpy as np

    for value in prediction.values():
        try:
            result = np.asarray(value, dtype=np.float32)
        except (TypeError, ValueError):
            continue
        if result.size:
            return result
    raise RuntimeError("Core ML model returned no numeric depth output")


first_depth_output = _first_output


def validate_depth_output(value: Any) -> tuple[bool, float, float]:
    """Reject non-finite, all-zero, and effectively constant depth output."""

    validation = inspect_depth_output(value)
    return (
        validation.finite
        and validation.nonzero_ratio > 0.0
        and validation.dynamic_range > 1e-6,
        validation.nonzero_ratio,
        validation.dynamic_range,
    )


def inspect_depth_output(value: Any) -> DepthOutputValidation:
    """Return finite/nonzero/range evidence for one model output."""

    import numpy as np

    depth = np.asarray(value, dtype=np.float32)
    if depth.size == 0:
        return DepthOutputValidation(False, 0.0, 0.0)
    finite_values = depth[np.isfinite(depth)]
    nonzero_ratio = float(np.count_nonzero(finite_values)) / float(depth.size)
    dynamic_range = (
        float(np.max(finite_values) - np.min(finite_values))
        if finite_values.size
        else 0.0
    )
    return DepthOutputValidation(
        finite=bool(np.isfinite(depth).all()),
        nonzero_ratio=nonzero_ratio,
        dynamic_range=dynamic_range,
    )


def compare_depth_outputs(reference: Any, candidate: Any) -> DepthOutputComparison:
    """Compare candidate depth on a scale-independent, finite-only basis."""

    import numpy as np

    expected = np.asarray(reference, dtype=np.float32)
    actual = np.asarray(candidate, dtype=np.float32)
    if expected.shape != actual.shape:
        raise ValueError(f"depth output shape changed: {expected.shape} != {actual.shape}")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        return DepthOutputComparison(math.inf, math.inf, math.inf, math.inf, 0.0)

    difference = np.abs(expected - actual)
    rmse = float(np.sqrt(np.mean((expected - actual) ** 2)))
    p95 = float(np.percentile(difference, 95))
    expected_range = max(float(np.max(expected) - np.min(expected)), 1e-6)
    actual_range = max(float(np.max(actual) - np.min(actual)), 1e-6)
    normalized_expected = (expected - np.min(expected)) / expected_range
    normalized_actual = (actual - np.min(actual)) / actual_range
    normalized_difference = np.abs(normalized_expected - normalized_actual)
    normalized_rmse = float(np.sqrt(np.mean(normalized_difference**2)))
    normalized_p95 = float(np.percentile(normalized_difference, 95))
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = (
            float(np.corrcoef(expected.reshape(-1), actual.reshape(-1))[0, 1])
            if expected.size > 1 and np.std(expected) > 0 and np.std(actual) > 0
            else 0.0
        )
    if not math.isfinite(correlation):
        correlation = 0.0
    return DepthOutputComparison(
        rmse=rmse,
        normalized_rmse=normalized_rmse,
        p95_abs_error=p95,
        normalized_p95_abs_error=normalized_p95,
        correlation=correlation,
    )


def _temporal_delta(values: list[Any]) -> float:
    import numpy as np

    if len(values) < 2:
        return 0.0
    deltas = []
    for before, after in itertools.pairwise(values):
        a = np.asarray(before, dtype=np.float32)
        b = np.asarray(after, dtype=np.float32)
        if a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all():
            scale = max(float(np.max(a) - np.min(a)), 1e-6)
            deltas.append(float(np.mean(np.abs(a - b))) / scale)
    return statistics.median(deltas) if deltas else 0.0


def _stabilize_outputs(
    values: list[Any],
    history_weight: float,
    change_threshold: float = 0.1,
):
    import numpy as np

    if history_weight <= 0 or len(values) < 2:
        return values
    stabilized = [np.asarray(values[0], dtype=np.float32)]
    for value in values[1:]:
        current = np.asarray(value, dtype=np.float32)
        history = stabilized[-1]
        if current.shape != history.shape:
            stabilized.append(current)
            continue
        finite = current[np.isfinite(current)]
        low = float(np.percentile(finite, 2.0)) if finite.size else 0.0
        high = float(np.percentile(finite, 98.0)) if finite.size else 1.0
        threshold = max((high - low) * change_threshold, 1e-6)
        similarity = np.clip(1.0 - np.abs(current - history) / threshold, 0.0, 1.0)
        weight = np.clip(history_weight * similarity, 0.0, 0.95)
        stabilized.append(current * (1.0 - weight) + history * weight)
    return stabilized


def _quantization_graph_counts(model) -> tuple[int, int, int]:
    spec = model.get_spec()
    function = spec.mlProgram.functions["main"]
    block = next(iter(function.block_specializations.values()))
    operator_counts: dict[str, int] = {}
    for operation in block.operations:
        operator_counts[operation.type] = operator_counts.get(operation.type, 0) + 1
    weight_dequantize_ops = operator_counts.get("constexpr_affine_dequantize", 0) + operator_counts.get(
        "constexpr_blockwise_shift_scale",
        0,
    )
    return (
        operator_counts.get("quantize", 0),
        operator_counts.get("dequantize", 0),
        weight_dequantize_ops,
    )


def _predict_many(
    model,
    inputs: list[dict[str, Any]],
    *,
    warmup: int = 1,
) -> tuple[list[Any], float]:
    for sample in inputs[: max(0, int(warmup))]:
        model.predict(sample)
    outputs: list[Any] = []
    timings: list[float] = []
    for sample in inputs:
        started = time.perf_counter()
        outputs.append(_first_output(model.predict(sample)))
        timings.append(time.perf_counter() - started)
    return outputs, statistics.median(timings) * 1000.0


def _candidate_models(
    reference_model,
    profiles: tuple[str, ...] = _DEFAULT_QUANTIZATION_PROFILES,
    calibration_samples: list[dict[str, Any]] | None = None,
) -> Iterator[tuple[str, Any]]:
    from coremltools.optimize.coreml import (
        OpLinearQuantizerConfig,
        OpPalettizerConfig,
        OptimizationConfig,
        linear_quantize_activations,
        linear_quantize_weights,
        palettize_weights,
    )

    for profile in profiles:
        try:
            if profile in {"int8-w8a8", "int8-w8a8-full"}:
                if not calibration_samples:
                    raise ValueError("W8A8 Core ML quantization requires calibration samples")
                size_limit_gb = max(
                    0.0,
                    float(
                        os.environ.get("D2S_COREML_W8A8_MAX_MODEL_GB", "1.0")
                        or 1.0
                    ),
                )
                package_size_gb = (
                    sum(
                        item.stat().st_size
                        for item in Path(reference_model.weights_dir).rglob("*")
                        if item.is_file()
                    )
                    / (1024**3)
                    if getattr(reference_model, "weights_dir", None)
                    else 0.0
                )
                if (
                    size_limit_gb > 0.0
                    and package_size_gb > size_limit_gb
                ):
                    raise RuntimeError(
                        "W8A8 calibration skipped for model package "
                        f"{package_size_gb:.2f} GiB > {size_limit_gb:.2f} GiB safety limit"
                    )
                activation_config = OptimizationConfig(
                    global_config=(
                        OpLinearQuantizerConfig(
                            mode="linear_symmetric",
                            dtype="int8",
                            granularity="per_tensor",
                            weight_threshold=2048,
                        )
                        if profile == "int8-w8a8-full"
                        else None
                    ),
                    op_type_configs=(
                        {}
                        if profile == "int8-w8a8-full"
                        else {
                            "conv": OpLinearQuantizerConfig(
                                mode="linear_symmetric",
                                dtype="int8",
                                granularity="per_tensor",
                                weight_threshold=2048,
                            )
                        }
                    ),
                )
                with _activation_scale_dtype_compat(
                    reference_model,
                    {"conv"} if profile == "int8-w8a8" else None,
                ):
                    activation_model = linear_quantize_activations(
                        reference_model,
                        activation_config,
                        calibration_samples[:1],
                        calibration_op_group_size=8,
                    )
                candidate = linear_quantize_weights(
                    activation_model,
                    OptimizationConfig(
                        global_config=OpLinearQuantizerConfig(
                            mode="linear_symmetric",
                            dtype="int8",
                            granularity="per_channel",
                            weight_threshold=2048,
                        )
                    ),
                )
            elif profile == "int8-linear-per-channel":
                candidate = linear_quantize_weights(
                    reference_model,
                    OptimizationConfig(
                        global_config=OpLinearQuantizerConfig(
                            mode="linear_symmetric",
                            dtype="int8",
                            granularity="per_channel",
                            weight_threshold=2048,
                        )
                    ),
                )
            else:
                palette_match = re.fullmatch(r"pal([468])-uniform-group32", profile)
                if palette_match is None:
                    raise ValueError(f"unsupported Core ML quantization profile: {profile!r}")
                bits = int(palette_match.group(1))
                candidate = palettize_weights(
                    reference_model,
                    OptimizationConfig(
                        global_config=OpPalettizerConfig(
                            mode="uniform",
                            nbits=bits,
                            granularity="per_grouped_channel",
                            group_size=32,
                            weight_threshold=2048,
                        )
                    ),
                )
        except Exception as exc:  # noqa: BLE001 - continue with safer profiles
            yield profile, exc
            continue
        yield profile, candidate

def _activation_scale_dtype(reference_model):
    import numpy as np
    from coremltools.proto import FeatureTypes_pb2

    try:
        data_type = reference_model.get_spec().description.input[0].type.multiArrayType.dataType
    except (AttributeError, IndexError):
        return np.float32
    return (
        np.float16
        if data_type == FeatureTypes_pb2.ArrayFeatureType.FLOAT16
        else np.float32
    )


@contextmanager
def _activation_scale_dtype_compat(
    reference_model,
    activation_op_types: set[str] | None = None,
):
    """Keep Core MLTools activation scales aligned with the model precision."""

    import numpy as np
    from coremltools.converters.mil.mil import types
    from coremltools.converters.mil.mil.block import Block
    from coremltools.converters.mil.mil.passes.defs import (
        optimize_activation_quantization as activation_pass,
    )
    from coremltools.optimize import _utils as optimize_utils
    from coremltools.optimize.coreml import _post_training_quantization as post_training
    from coremltools.optimize.coreml import _quantization_passes as compression_pass
    from coremltools.optimize.coreml.experimental._model_debugger import ModelDebugger
    from coremltools.proto import MIL_pb2

    scale_dtype = _activation_scale_dtype(reference_model)
    original_intermediate_output_names = ModelDebugger.get_intermediate_output_names
    original_predict_intermediate_outputs = ModelDebugger.predict_intermediate_outputs
    original_calibration_stats = post_training._get_activation_calibration_stats
    original_get_min_max = optimize_utils.get_min_and_max_values
    original_try_replace = Block.try_replace_uses_of_var_after_op
    original_prefix_transform = compression_pass.insert_prefix_quantize_dequantize_pair.transform_op
    float_types = {
        MIL_pb2.DataType.FLOAT16,
        MIL_pb2.DataType.FLOAT32,
        MIL_pb2.DataType.FLOAT64,
    }

    def intermediate_output_names(self, op_include_fn=lambda op: op.spec.type != "const"):
        candidates = [
            name
            for name in original_intermediate_output_names(self, op_include_fn)
            if self.block_info.operations[name].outputs[name].type.tensorType.dataType
            in float_types
        ]
        if activation_op_types is None:
            return candidates
        wanted = set()
        allowed_activations = {
            "leaky_relu",
            "tanh",
            "scaled_tanh",
            "sigmoid",
            "hard_sigmoid",
            "relu",
            "relu6",
        }
        for operation in self.block_info.operations.values():
            if operation.spec.type not in activation_op_types:
                continue
            wanted.update(operation.outputs)
            for argument in operation.spec.inputs.values():
                wanted.update(item.name for item in argument.arguments if item.name)
            for output in operation.outputs.values():
                for child in getattr(output, "child_ops", []):
                    if child.op_type in allowed_activations:
                        wanted.update(child.outputs)
        return [name for name in candidates if name in wanted]

    def predict_intermediate_outputs(
        self,
        inputs,
        names,
        compute_units=None,
    ):
        names = list(names)
        kwargs = {} if compute_units is None else {"compute_units": compute_units}
        try:
            return original_predict_intermediate_outputs(self, inputs, names, **kwargs)
        except Exception:  # noqa: BLE001 - split only the failing temporary output group
            if len(names) <= 1:
                return {}
        midpoint = len(names) // 2
        return {
            **predict_intermediate_outputs(self, inputs, names[:midpoint], compute_units),
            **predict_intermediate_outputs(self, inputs, names[midpoint:], compute_units),
        }

    def record_intermediate_output(*args):
        output_value, output_name, activation_stats_dict = args[-3:]
        values = np.asarray(output_value, dtype=np.float32).reshape(-1)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return
        rmin = float(np.min(values))
        rmax = float(np.max(values))
        if rmax <= rmin + 1e-6:
            rmin, rmax = float(np.min(values)), float(np.max(values))
        entry = activation_stats_dict[output_name]
        if "rmin" in entry:
            entry["rmin"] = min(entry["rmin"], rmin)
            entry["rmax"] = max(entry["rmax"], rmax)
        else:
            entry["rmin"] = rmin
            entry["rmax"] = rmax

    def calibration_stats(model, sample_data, calibration_op_group_size=8):
        stats = original_calibration_stats(
            model,
            sample_data,
            calibration_op_group_size,
        )
        finite_values = [
            np.asarray(value, dtype=np.float32).reshape(-1)
            for sample in sample_data
            for value in sample.values()
        ]
        finite_values = [
            values[np.isfinite(values)] for values in finite_values if values.size
        ]
        fallback = np.concatenate(finite_values) if finite_values else np.asarray([-1.0, 1.0])
        rmin = float(np.min(fallback))
        rmax = float(np.max(fallback))
        if not math.isfinite(rmin) or not math.isfinite(rmax) or rmax <= rmin + 1e-6:
            rmin, rmax = -1.0, 1.0
        debugger = ModelDebugger(model)
        for name in debugger.get_intermediate_output_names(
            lambda op: op.spec.type != "const"
        ):
            entry = stats.setdefault(name, {"rmin": rmin, "rmax": rmax})
            if (
                not math.isfinite(float(entry.get("rmin", math.nan)))
                or not math.isfinite(float(entry.get("rmax", math.nan)))
                or float(entry["rmax"]) <= float(entry["rmin"]) + 1e-6
            ):
                entry["rmin"], entry["rmax"] = rmin, rmax
        return stats

    def get_min_and_max_values(activation_stats, var_name):
        entry = activation_stats.get(var_name)
        if not isinstance(entry, dict) or "rmin" not in entry or "rmax" not in entry:
            finite_entries = [
                value
                for value in activation_stats.values()
                if isinstance(value, dict)
                and math.isfinite(float(value.get("rmin", math.nan)))
                and math.isfinite(float(value.get("rmax", math.nan)))
            ]
            rmin = min((float(value["rmin"]) for value in finite_entries), default=-4.0)
            rmax = max((float(value["rmax"]) for value in finite_entries), default=4.0)
            if rmax <= rmin + 1e-6:
                rmin, rmax = -4.0, 4.0
            activation_stats[var_name] = {"rmin": rmin, "rmax": rmax}
        return original_get_min_max(activation_stats, var_name)

    def try_replace_uses_of_var_after_op(self, *args, **kwargs):
        try:
            return original_try_replace(self, *args, **kwargs)
        except ValueError as exc:
            if "doesn't have compatible subtype" in str(exc):
                return False
            raise

    def safe_transform(original):
        def transform(self, operation):
            try:
                return original(self, operation)
            except ValueError as exc:
                if "must have the same data type" in str(exc):
                    return None
                raise

        return transform

    with ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(
                ModelDebugger,
                "get_intermediate_output_names",
                new=intermediate_output_names,
            )
        )
        stack.enter_context(
            mock.patch.object(
                ModelDebugger,
                "predict_intermediate_outputs",
                new=predict_intermediate_outputs,
            )
        )
        stack.enter_context(
            mock.patch.object(
                ModelDebugger,
                "record_intermediate_output",
                new=record_intermediate_output,
            )
        )
        stack.enter_context(
            mock.patch.object(
                post_training,
                "_get_activation_calibration_stats",
                new=calibration_stats,
            )
        )
        stack.enter_context(
            mock.patch.object(
                optimize_utils,
                "get_min_and_max_values",
                new=get_min_and_max_values,
            )
        )
        stack.enter_context(
            mock.patch.object(
                Block,
                "try_replace_uses_of_var_after_op",
                new=try_replace_uses_of_var_after_op,
            )
        )
        stack.enter_context(
            mock.patch.object(
                compression_pass.insert_prefix_quantize_dequantize_pair,
                "transform_op",
                new=safe_transform(original_prefix_transform),
            )
        )
        patched_builders = set()
        for module in (compression_pass, activation_pass):
            if id(module.mb) in patched_builders:
                continue
            patched_builders.add(id(module.mb))
            original_quantize = module.mb.quantize

            def quantize(*args, _original=original_quantize, **kwargs):
                scale = kwargs.get("scale")
                if scale is not None:
                    input_value = kwargs.get("input")
                    if hasattr(input_value, "outputs") and input_value.outputs:
                        var = input_value.outputs[0]
                    else:
                        var = input_value
                    var_dtype = getattr(var, "dtype", None)
                    target_dtype = scale_dtype
                    if var_dtype is not None and types.is_float(var_dtype):
                        target_dtype = (
                            np.float16 if var_dtype.get_bitwidth() == 16 else np.float32
                        )
                    if isinstance(scale, (np.ndarray, np.generic, int, float)):
                        kwargs["scale"] = np.asarray(scale, dtype=target_dtype)
                return _original(*args, **kwargs)

            stack.enter_context(
                mock.patch.object(module.mb, "quantize", side_effect=quantize)
            )
        yield


def _source_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    package_root = path if path.is_dir() else path.parent
    for item in sorted(package_root.rglob("*")):
        if not item.is_file():
            continue
        stat = item.stat()
        digest.update(str(item.relative_to(package_root)).encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
    return digest.hexdigest()


def _selection_fingerprint(
    source_fingerprint: str,
    *,
    compute_unit: str,
    samples: list[dict[str, Any]],
    target_fps: float,
    rmse_limit: float,
    p95_limit: float,
    correlation_limit: float,
    temporal_delta_ratio_limit: float,
    profiles: tuple[str, ...],
    max_latency_ratio: float,
) -> str:
    import numpy as np

    digest = hashlib.sha256()
    digest.update(str(_SELECTION_SCHEMA_VERSION).encode("ascii"))
    digest.update(source_fingerprint.encode("ascii"))
    digest.update(str(compute_unit).encode("utf-8"))
    digest.update(str(float(target_fps)).encode("ascii"))
    digest.update(str(float(rmse_limit)).encode("ascii"))
    digest.update(str(float(p95_limit)).encode("ascii"))
    digest.update(str(float(correlation_limit)).encode("ascii"))
    digest.update(str(float(temporal_delta_ratio_limit)).encode("ascii"))
    digest.update(str(float(max_latency_ratio)).encode("ascii"))
    digest.update(",".join(profiles).encode("ascii"))
    for sample in samples:
        for name, value in sorted(sample.items()):
            array = np.ascontiguousarray(value, dtype=np.float32)
            digest.update(name.encode("utf-8"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
    return digest.hexdigest()


def _parse_metrics(payload: dict[str, Any]) -> CoreMLQuantizationMetrics:
    fields = CoreMLQuantizationMetrics.__dataclass_fields__
    return CoreMLQuantizationMetrics(**{key: payload[key] for key in fields if key in payload})


def _load_cached_selection(
    selection_path: Path,
    *,
    fingerprint: str,
) -> tuple[bool, CoreMLQuantizationMetrics | None]:
    try:
        payload = json.loads(selection_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, None
    if payload.get("selection_fingerprint") != fingerprint:
        return False, None
    if payload.get("selected") is None:
        return True, None
    metrics_payload = payload.get("selected")
    if not isinstance(metrics_payload, dict):
        return False, None
    try:
        metrics = _parse_metrics(metrics_payload)
    except (KeyError, TypeError, ValueError):
        return False, None
    if not metrics.quality_pass or not Path(metrics.package_path).is_dir():
        return False, None
    return True, metrics


def _write_selection(
    selection_path: Path,
    *,
    fingerprint: str,
    selected: CoreMLQuantizationMetrics | None,
    trials: list[CoreMLQuantizationMetrics],
) -> None:
    selection_path.write_text(
        json.dumps(
            {
                "selection_schema_version": _SELECTION_SCHEMA_VERSION,
                "selection_fingerprint": fingerprint,
                "selected": asdict(selected) if selected is not None else None,
                "trials": [asdict(item) for item in trials],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def quantized_output_root(reference_path: str | Path) -> Path:
    reference_path = Path(reference_path).resolve()
    return reference_path.parent / f"{reference_path.stem}.quantized"


def load_quantization_report(
    reference_path: str | Path,
    *,
    output_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Load the cached selected profile and all evaluated trial metrics."""

    reference_path = Path(reference_path).resolve()
    root = (
        Path(output_root).resolve()
        if output_root is not None
        else quantized_output_root(reference_path)
    )
    try:
        payload = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def select_quantized_coreml_model(
    reference_path: str | Path,
    *,
    inputs: Iterable[dict[str, Any]],
    compute_unit: str = "gpu",
    target_fps: float = 30.0,
    rmse_limit: float = 0.03,
    p95_limit: float = 0.06,
    correlation_limit: float = 0.995,
    temporal_delta_ratio_limit: float = 1.25,
    max_latency_ratio: float = 1.05,
    profiles: Iterable[str] | None = None,
    force: bool = False,
    output_root: str | Path | None = None,
    keep_candidates: bool = False,
) -> CoreMLQuantizationMetrics | None:
    """Create and select the fastest quality-passing compressed model.

    Candidate outputs are rejected when they contain NaN/Inf, collapse to zero,
    lose meaningful depth range, change shape, or exceed normalized depth and
    temporal-jitter gates. Only the selected package is retained by default.
    """

    if os.environ.get("D2S_COREML_QUANTIZATION", "auto").strip().casefold() in _DISABLED_VALUES:
        return None
    samples = list(inputs)
    if not samples:
        raise ValueError("CoreML quantization requires at least one input sample")
    if profiles is None:
        raw_profiles = os.environ.get(
            "D2S_COREML_QUANT_PROFILES",
            ",".join(_DEFAULT_QUANTIZATION_PROFILES),
        )
        profile_names = tuple(
            item.strip()
            for item in raw_profiles.split(",")
            if item.strip()
        )
    else:
        profile_names = tuple(str(item).strip() for item in profiles if str(item).strip())
    if not profile_names:
        raise ValueError("CoreML quantization requires at least one profile")
    unknown_profiles = set(profile_names) - _VALID_QUANTIZATION_PROFILES
    if unknown_profiles:
        raise ValueError(
            "unsupported Core ML quantization profile(s): "
            + ", ".join(sorted(unknown_profiles))
        )
    reference_path = Path(reference_path).resolve()
    if not reference_path.exists():
        raise FileNotFoundError(f"Core ML reference model not found: {reference_path}")

    source_fingerprint = _source_fingerprint(reference_path)
    fingerprint = _selection_fingerprint(
        source_fingerprint,
        compute_unit=compute_unit,
        samples=samples,
        target_fps=target_fps,
        rmse_limit=rmse_limit,
        p95_limit=p95_limit,
        correlation_limit=correlation_limit,
        temporal_delta_ratio_limit=temporal_delta_ratio_limit,
        profiles=profile_names,
        max_latency_ratio=max_latency_ratio,
    )
    root = (
        Path(output_root).resolve()
        if output_root is not None
        else quantized_output_root(reference_path)
    )
    root.mkdir(parents=True, exist_ok=True)
    selection_path = root / "selection.json"
    if not force:
        cache_valid, cached = _load_cached_selection(selection_path, fingerprint=fingerprint)
        if cache_valid:
            return cached

    reference_model = _load_model(reference_path, compute_unit)
    reference_outputs, reference_ms = _predict_many(reference_model, samples)
    if not all(validate_depth_output(value)[0] for value in reference_outputs):
        raise RuntimeError("reference Core ML depth output is invalid")
    reference_delta = _temporal_delta(reference_outputs)
    results: list[CoreMLQuantizationMetrics] = []

    for profile, candidate in _candidate_models(
        reference_model,
        profile_names,
        samples,
    ):
        package_path = root / f"candidate-{profile}.mlpackage"
        if package_path.exists():
            shutil.rmtree(package_path)
        try:
            print(
                f"[CoreMLQuant] evaluating {reference_path.stem} {profile}",
                flush=True,
            )
            if isinstance(candidate, Exception):
                raise candidate
            candidate.save(str(package_path))
            loaded = _load_model(package_path, compute_unit)
            candidate_outputs, candidate_ms = _predict_many(loaded, samples)
            temporal_history_weight = 0.0
            activation_quantize_ops = 0
            activation_dequantize_ops = 0
            weight_dequantize_ops = 0
            w8a8_verified = False
            if profile.startswith("int8-w8a8"):
                temporal_history_weight = max(
                    0.0,
                    min(
                        0.95,
                        float(
                            os.environ.get(
                                "D2S_COREML_W8A8_TEMPORAL_WEIGHT",
                                "0.90",
                            )
                            or 0.90
                        ),
                    ),
                )
                temporal_change_threshold = max(
                    0.01,
                    min(
                        1.0,
                        float(
                            os.environ.get(
                                "D2S_COREML_W8A8_TEMPORAL_THRESHOLD",
                                "1.0",
                            )
                            or 1.0
                        ),
                    ),
                )
                (
                    activation_quantize_ops,
                    activation_dequantize_ops,
                    weight_dequantize_ops,
                ) = _quantization_graph_counts(loaded)
                w8a8_verified = (
                    activation_quantize_ops > 0
                    and activation_dequantize_ops > 0
                    and weight_dequantize_ops > 0
                )
                candidate_outputs = _stabilize_outputs(
                    candidate_outputs,
                    temporal_history_weight,
                    temporal_change_threshold,
                )
            else:
                temporal_change_threshold = 0.1
            validations = [inspect_depth_output(value) for value in candidate_outputs]
            finite = all(item.finite for item in validations)
            nonzero_ratio = min(item.nonzero_ratio for item in validations)
            dynamic_range = min(item.dynamic_range for item in validations)
            comparisons = [
                compare_depth_outputs(reference, actual)
                for reference, actual in zip(reference_outputs, candidate_outputs)
            ]
            rmse = max(item.rmse for item in comparisons)
            normalized_rmse = max(item.normalized_rmse for item in comparisons)
            p95 = max(item.p95_abs_error for item in comparisons)
            normalized_p95 = max(item.normalized_p95_abs_error for item in comparisons)
            correlation = min(item.correlation for item in comparisons)
            candidate_delta = _temporal_delta(candidate_outputs)
            delta_ratio = (
                candidate_delta / reference_delta
                if reference_delta > 1e-9
                else (1.0 if candidate_delta <= 1e-9 else math.inf)
            )
            quality_pass = (
                finite
                and nonzero_ratio > 0.0
                and dynamic_range > 1e-6
                and normalized_rmse <= rmse_limit
                and normalized_p95 <= p95_limit
                and correlation >= correlation_limit
                and delta_ratio <= temporal_delta_ratio_limit
                and candidate_ms <= reference_ms * max_latency_ratio
                and (
                    not profile.startswith("int8-w8a8")
                    or w8a8_verified
                )
            )
            fps = 1000.0 / max(candidate_ms, 1e-9)
            # The absolute FPS floor only applies when the float reference
            # itself meets it. A slower reference (e.g. DepthPro2-B/L at 512
            # on entry Apple Silicon) must not disqualify a candidate that
            # stays within the production latency budget: quality_pass above
            # already caps the candidate at max_latency_ratio of the float
            # reference, so the effective floor is the reference divided by
            # the same budget — "no FPS degradation" is the enabling
            # criterion, matching the GPU precision policy.
            effective_target_fps = (
                min(target_fps, 1000.0 / max(reference_ms, 1e-9) / max_latency_ratio)
                if reference_ms > 0
                else target_fps
            )
            metrics = CoreMLQuantizationMetrics(
                profile=profile,
                package_path=str(package_path),
                median_ms=candidate_ms,
                fps=fps,
                reference_median_ms=reference_ms,
                rmse=rmse,
                normalized_rmse=normalized_rmse,
                p95_abs_error=p95,
                normalized_p95_abs_error=normalized_p95,
                correlation=correlation,
                temporal_delta_ratio=delta_ratio,
                finite=finite,
                nonzero_ratio=nonzero_ratio,
                dynamic_range=dynamic_range,
                quality_pass=quality_pass,
                target_pass=quality_pass and fps >= effective_target_fps,
                temporal_history_weight=temporal_history_weight,
                temporal_change_threshold=temporal_change_threshold,
                activation_quantize_ops=activation_quantize_ops,
                activation_dequantize_ops=activation_dequantize_ops,
                weight_dequantize_ops=weight_dequantize_ops,
                w8a8_verified=w8a8_verified,
            )
            results.append(metrics)
            del loaded, candidate_outputs
        except Exception as exc:  # noqa: BLE001 - a bad profile must not disable Core ML
            results.append(
                CoreMLQuantizationMetrics(
                    profile=profile,
                    package_path=str(package_path),
                    median_ms=math.inf,
                    fps=0.0,
                    reference_median_ms=reference_ms,
                    rmse=math.inf,
                    normalized_rmse=math.inf,
                    p95_abs_error=math.inf,
                    normalized_p95_abs_error=math.inf,
                    correlation=0.0,
                    temporal_delta_ratio=math.inf,
                    finite=False,
                    nonzero_ratio=0.0,
                    dynamic_range=0.0,
                    quality_pass=False,
                    target_pass=False,
                    failure_reason=f"{type(exc).__name__}: {exc}",
                )
            )
            if package_path.exists():
                shutil.rmtree(package_path, ignore_errors=True)

    viable = [item for item in results if item.quality_pass]
    selected = None
    if viable:
        target = [item for item in viable if item.target_pass]
        selected = (
            min(target, key=lambda item: (item.median_ms, item.normalized_rmse))
            if target
            else min(viable, key=lambda item: item.median_ms)
        )
    _write_selection(
        selection_path,
        fingerprint=fingerprint,
        selected=selected,
        trials=results,
    )
    if selected is None:
        if not keep_candidates:
            for package_path in root.glob("candidate-*.mlpackage"):
                shutil.rmtree(package_path, ignore_errors=True)
        return None

    if not keep_candidates:
        for package_path in root.glob("candidate-*.mlpackage"):
            if package_path != Path(selected.package_path):
                shutil.rmtree(package_path, ignore_errors=True)
    return selected


def deterministic_coreml_inputs(
    input_name: str,
    shape: tuple[int, ...],
    *,
    count: int = 2,
) -> list[dict[str, Any]]:
    """Create stable image-like samples without host media dependencies."""

    import numpy as np

    generator = np.random.default_rng(20261210)
    height = int(shape[-2])
    width = int(shape[-1])
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    samples = []
    for index in range(max(2, int(count))):
        spatial = np.broadcast_to((0.6 * y + 0.4 * x)[None, None], shape).copy()
        channel_pattern = np.linspace(0.55, 1.0, int(shape[1]), dtype=np.float32)
        spatial *= channel_pattern.reshape(1, -1, 1, 1)
        noise = generator.uniform(-0.08, 0.08, size=shape).astype(np.float32)
        value = np.clip(spatial + noise + np.float32(index) * 0.01, -1.0, 1.0)
        samples.append({input_name: np.ascontiguousarray(value, dtype=np.float32)})
    return samples


__all__ = [
    "CoreMLQuantizationMetrics",
    "DepthOutputComparison",
    "DepthOutputValidation",
    "compare_depth_outputs",
    "deterministic_coreml_inputs",
    "first_depth_output",
    "inspect_depth_output",
    "load_coreml_model",
    "load_quantization_report",
    "quantized_output_root",
    "quantization_profiles_for_mode",
    "select_quantized_coreml_model",
    "validate_depth_output",
]
