import sys

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Core ML export helpers are macOS only")


class _Model(torch.nn.Module):
    def forward(self, x):
        rows, columns = torch.meshgrid(torch.arange(3), torch.arange(4), indexing="ij")
        indices = torch.linspace(0, 11, 5, dtype=torch.long)
        mask = (x.flatten() > 0).index_select(0, indices)
        count = mask.sum().clamp_min(1)
        attention = F.scaled_dot_product_attention(x, x, x)
        return attention, rows, columns, indices, mask, count, torch.isfinite(x / 0)


def test_replacements_give_the_same_values_and_are_undone():
    from stereo_runtime.providers.apple.coreml_export_compat import fixed_shape_export

    model, x = _Model(), torch.randn(1, 3, 4)
    expected = model(x)
    originals = (torch.meshgrid, torch.linspace, torch.isfinite, torch.Tensor.index_select,
                 torch.Tensor.clamp_min, F.scaled_dot_product_attention, torch.autocast)
    with fixed_shape_export(model, x):
        assert torch.meshgrid is not originals[0]
        actual = model(x)

    for want, got in zip(expected, actual):
        torch.testing.assert_close(got, want)
    assert originals == (torch.meshgrid, torch.linspace, torch.isfinite, torch.Tensor.index_select,
                         torch.Tensor.clamp_min, F.scaled_dot_product_attention, torch.autocast)


@pytest.mark.parametrize("model_id", [
    "depth-anything/DA3-SMALL",
    "depth-anything/DA3MONO-LARGE",
    "depth-anything/DA3METRIC-LARGE",
    "depth-anything/Metric-Video-Depth-Anything-Small",
    "lc700x/InfiniDepth-Small",
])
def test_models_transformers_cannot_read_use_the_export_loader(model_id):
    from stereo_runtime.providers.apple.pytorch_mps import ExportWrapperDepthMpsProvider, create_pytorch_mps_provider

    provider = create_pytorch_mps_provider(model_id=model_id, use_coreml=True)

    assert isinstance(provider, ExportWrapperDepthMpsProvider)
    assert provider._coreml_compute_units() == "gpu"


def test_infinidepth_gets_raw_rgb():
    from stereo_runtime.providers.apple.pytorch_mps import create_pytorch_mps_provider

    provider = create_pytorch_mps_provider(model_id="lc700x/InfiniDepth-Small", use_coreml=True)
    mean, std = provider._input_normalization(torch.device("cpu"))

    assert provider.patch_size == 16
    assert mean.abs().sum() == 0 and bool((std == 1).all())
