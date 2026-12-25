"""Equivalent stand-ins for operations Core ML cannot convert.

They apply only while a model is exported (or run as the reference for that
export) on macOS. The model code other platforms run is not changed.

- autocast is turned off: it yields BFloat16 constants on the CPU.
- ``torch.meshgrid`` of two vectors is written as reshape and expand.
- Integer ``torch.linspace`` becomes a constant (the converter ignores its
  dtype and would index with floats).
- Attention is written out with the 1/sqrt(d) scale split over query and key,
  so the Float16 product cannot overflow, and the row maximum is subtracted
  before softmax, which leaves the result unchanged.
- ``torch.isfinite`` is written as a comparison.
- ``Tensor.index_select`` on a boolean mask goes through integers.
- DINOv2 position embeddings are computed once with the model's own bicubic
  resize and then used as constants, since the input size is fixed.
"""

from __future__ import annotations

import contextlib
import copy

import torch


def _meshgrid(original):
    def meshgrid(*tensors, indexing="ij"):
        if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
            tensors = tuple(tensors[0])
        if len(tensors) != 2:
            return original(*tensors, indexing=indexing)
        first, second = (value.reshape(-1) for value in tensors)
        rows, columns = first.shape[0], second.shape[0]
        if indexing == "xy":
            return first.reshape(1, -1).expand(columns, rows), second.reshape(-1, 1).expand(columns, rows)
        return first.reshape(-1, 1).expand(rows, columns), second.reshape(1, -1).expand(rows, columns)

    return meshgrid


def _linspace(original):
    def linspace(start, end, steps, *args, **kwargs):
        dtype = kwargs.get("dtype")
        if dtype is None or dtype.is_floating_point:
            return original(start, end, steps, *args, **kwargs)
        values = original(int(start), int(end), int(steps), dtype=dtype)
        return torch.tensor(values.tolist(), dtype=dtype, device=kwargs.get("device"))

    return linspace


def _attention(original):
    def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
        if is_causal or dropout_p:
            return original(query, key, value, attn_mask, dropout_p, is_causal, scale=scale)
        factor = (int(query.shape[-1]) ** -0.5 if scale is None else float(scale)) ** 0.5
        scores = torch.matmul(query * factor, (key * factor).transpose(-2, -1))
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = torch.where(attn_mask, scores, torch.full_like(scores, -1.0e4))
            else:
                scores = scores + attn_mask
        scores = scores - scores.amax(dim=-1, keepdim=True)
        return torch.matmul(scores.softmax(dim=-1), value)

    return attention


def _index_select(original):
    def index_select(self, dim, index):
        if self.dtype == torch.bool:
            return original(self.to(torch.int32), dim, index).to(torch.bool)
        return original(self, dim, index)

    return index_select


def _isfinite(value):
    return value.abs() < float("inf")  # false for NaN too


def _clamp_min(original):
    def clamp_min(self, *args, **kwargs):
        # The converter needs both sides in one type, which fails for integers.
        if self.dtype in (torch.int32, torch.int64) and len(args) == 1 and not kwargs:
            floor = torch.full_like(self, int(args[0]))
            return torch.where(self < floor, floor, self)
        return original(self, *args, **kwargs)

    return clamp_min


def export_copy(model: torch.nn.Module) -> torch.nn.Module:
    """A CPU copy to export, so that the running model keeps its device and caches.

    DA3 caches position tensors per grid size on whichever device ran first.
    """
    model = copy.deepcopy(model).to("cpu").float().eval()
    for module in model.modules():
        for holder in (module, *vars(module).values()):
            for name in ("position_cache", "frequencies_cache"):
                cache = getattr(holder, name, None)
                if isinstance(cache, dict):
                    cache.clear()
    return model


@contextlib.contextmanager
def fixed_shape_export(model: torch.nn.Module, example: torch.Tensor):
    """Make ``model`` convertible for inputs shaped like ``example``; undone on exit."""
    functional = torch.nn.functional
    originals = (torch.autocast, torch.meshgrid, torch.linspace, functional.scaled_dot_product_attention)
    _, original_meshgrid, original_linspace, original_attention = originals
    original_index_select = torch.Tensor.index_select
    original_isfinite = torch.isfinite
    original_clamp_min = torch.Tensor.clamp_min
    patched: list[torch.nn.Module] = []
    torch.autocast = lambda *args, **kwargs: contextlib.nullcontext()
    torch.meshgrid = _meshgrid(original_meshgrid)
    torch.linspace = _linspace(original_linspace)
    functional.scaled_dot_product_attention = _attention(original_attention)
    torch.Tensor.index_select = _index_select(original_index_select)
    torch.isfinite = _isfinite
    torch.Tensor.clamp_min = _clamp_min(original_clamp_min)
    try:
        positions: dict[torch.nn.Module, torch.Tensor] = {}
        targets = [
            module
            for module in model.modules()
            if hasattr(module, "interpolate_pos_encoding") and hasattr(module, "pos_embed")
        ]
        for module in targets:
            def record(x, a, b, _module=module, _original=module.interpolate_pos_encoding):
                positions[_module] = _original(x, a, b).detach().clone()
                return positions[_module]

            module.interpolate_pos_encoding = record
            patched.append(module)
        if targets:
            with torch.no_grad():
                model(example)
        for module in targets:
            # Remove the recorder first so that unused modules keep their own method.
            del module.interpolate_pos_encoding
            if module in positions:
                module.interpolate_pos_encoding = lambda x, a, b, _value=positions[module]: _value.to(x.device)
        yield
    finally:
        for module in patched:
            module.__dict__.pop("interpolate_pos_encoding", None)
        torch.autocast, torch.meshgrid, torch.linspace = originals[:3]
        functional.scaled_dot_product_attention = original_attention
        torch.Tensor.index_select = original_index_select
        torch.isfinite = original_isfinite
        torch.Tensor.clamp_min = original_clamp_min


__all__ = ["export_copy", "fixed_shape_export"]
