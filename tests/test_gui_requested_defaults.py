"""Release defaults selected for v3.0beta04 portable packages."""

from gui.config import DEFAULTS, default_depth_model


def test_default_depth_model_is_distill_base_on_all_platforms() -> None:
    assert default_depth_model("Windows") == "Distill-Any-Depth-Base"
    assert default_depth_model("Darwin") == "Distill-Any-Depth-Base"
    assert DEFAULTS["Depth Model"] == "Distill-Any-Depth-Base"


def test_xr_preview_is_disabled_and_depth_resolution_is_518_by_default() -> None:
    assert DEFAULTS["XR Preview Window"] is False
    assert DEFAULTS["Depth Resolution"] == 518
