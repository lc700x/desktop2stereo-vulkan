import ctypes
import os
from types import SimpleNamespace

import pytest

import xr_viewer


@pytest.mark.skipif(os.name != "nt", reason="Windows elevation only")
@pytest.mark.parametrize("elevated", [True, False])
def test_api_layer_path_is_dropped_only_when_elevated(monkeypatch, elevated):
    shell32 = SimpleNamespace(IsUserAnAdmin=lambda: int(elevated))
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(shell32=shell32))
    monkeypatch.setenv("XR_API_LAYER_PATH", "layers")

    xr_viewer.drop_ignored_api_layer_path()

    assert ("XR_API_LAYER_PATH" in os.environ) is not elevated
