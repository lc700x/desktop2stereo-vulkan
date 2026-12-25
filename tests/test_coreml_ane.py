from __future__ import annotations

import json

import torch
from stereo_runtime.providers.apple import coreml_ane
from transformers import Dinov2Config, Dinov2Model


def _tiny_dinov2() -> Dinov2Model:
    torch.manual_seed(0)
    config = Dinov2Config(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, image_size=28, patch_size=14
    )
    return Dinov2Model(config).eval()


def test_ane_rewrite_matches_the_source_model_and_leaves_it_untouched():
    model = _tiny_dinov2()
    pixels = torch.randn(1, 3, 28, 28)

    rewritten, blocks = coreml_ane.rewrite_for_ane(model)

    with torch.no_grad():
        torch.testing.assert_close(
            rewritten(pixel_values=pixels).last_hidden_state,
            model(pixel_values=pixels).last_hidden_state,
        )
    assert blocks == 2
    assert not any("forward" in vars(module) for module in model.modules())


def test_ane_rewrite_leaves_other_architectures_alone():
    assert coreml_ane.rewrite_for_ane(torch.nn.Sequential(torch.nn.Linear(4, 4)))[1] == 0


def _select(tmp_path, monkeypatch, *, selected, compute_units="ane"):
    baseline = tmp_path / "model_fp16_28x28.mlpackage"
    exported = []

    def export(model, path):
        exported.append(path)
        path.mkdir()

    monkeypatch.setattr(coreml_ane, "_evaluate", lambda *_args: {
        "selected": selected, "baseline_ms": 60.0, "candidate_ms": 40.0,
        "normalized_rmse": 0.01, "finite": True,
    })
    kwargs = {
        "load_model": _tiny_dinov2, "export": export, "run_source": lambda _model, _sample: None,
        "inputs": [{}], "compute_units": compute_units,
    }
    first = coreml_ane.select_ane_layout(baseline, **kwargs)
    second = coreml_ane.select_ane_layout(baseline, **kwargs)
    assert first == second
    return baseline, first, exported


def test_ane_layout_is_used_only_when_it_passes_and_is_measured_once(tmp_path, monkeypatch):
    baseline, chosen, exported = _select(tmp_path, monkeypatch, selected=True)

    assert chosen.name == "model_fp16_28x28.ane.mlpackage"
    assert exported == [chosen]
    assert json.loads((tmp_path / "model_fp16_28x28.ane.json").read_text())["units"]["ane"]["selected"] is True
    assert baseline != chosen


def test_ane_layout_is_converted_once_for_both_compute_unit_settings(tmp_path, monkeypatch):
    baseline, chosen, exported = _select(tmp_path, monkeypatch, selected=True)
    again = coreml_ane.select_ane_layout(
        baseline, load_model=_tiny_dinov2, export=lambda *_args: exported.append("again"),
        run_source=lambda _model, _sample: None, inputs=[{}], compute_units="all",
    )

    assert again == chosen
    assert exported == [chosen]
    units = json.loads((tmp_path / "model_fp16_28x28.ane.json").read_text())["units"]
    assert set(units) == {"ane", "all"}


def test_ane_layout_that_fails_the_gate_keeps_the_baseline(tmp_path, monkeypatch):
    baseline, chosen, exported = _select(tmp_path, monkeypatch, selected=False)

    assert chosen == baseline
    assert len(exported) == 1


def test_ane_layout_is_skipped_where_the_neural_engine_is_not_used(tmp_path, monkeypatch):
    baseline, chosen, exported = _select(tmp_path, monkeypatch, selected=True, compute_units="gpu")

    assert chosen == baseline
    assert exported == []
