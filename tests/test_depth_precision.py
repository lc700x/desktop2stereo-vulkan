from __future__ import annotations

import pytest
from stereo_runtime.precision import (
    PRECISION_AUTO_OPTION,
    is_auto_precision,
    normalize_precision,
    precision_from_settings,
    precision_selection_from_settings,
    precision_selection_setting,
    precision_setting,
)
from utils.runtime_exports import RuntimeExports


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("FP32", "fp32"),
        ("FP16", "fp16"),
        ("FP8", "fp8"),
        ("fp8e4m3", "fp8"),
        ("Int8", "int8"),
        ("NVFP4", "nvfp4"),
        ("MXFP4", "mxfp4"),
        ("INT4", "int4"),
        ("float32", "fp32"),
        ("qint8", "int8"),
    ],
)
def test_normalize_precision_accepts_user_and_runtime_spellings(value, expected):
    assert normalize_precision(value) == expected


def test_precision_prefers_new_value_over_legacy_fp16_flag():
    assert precision_from_settings({"Precision": "INT8", "FP16": False}) == "int8"


def test_precision_migrates_legacy_fp16_flag():
    assert precision_from_settings({"FP16": True}) == "fp16"
    assert precision_from_settings({"FP16": False}) == "fp32"


def test_auto_precision_helpers_and_safe_default():
    assert is_auto_precision("Auto")
    assert is_auto_precision("auto")
    assert not is_auto_precision("FP16")
    assert not is_auto_precision(None)
    assert PRECISION_AUTO_OPTION == "Auto"
    assert normalize_precision("Auto") == "fp16"
    assert precision_from_settings({"Precision": "Auto", "FP16": False}) == "fp16"
    assert precision_selection_from_settings({"Precision": "Auto"}) == "Auto"
    assert precision_selection_from_settings({"Precision": "FP8"}) == "FP8"
    assert precision_selection_setting("Auto") == "Auto"
    assert precision_selection_setting("fp8") == "FP8"
    assert precision_selection_setting("unknown", default="Auto") == "Auto"
    assert precision_selection_setting(None, default="FP16") == "FP16"


def test_precision_round_trips_display_value():
    assert precision_setting("fp8") == "FP8"
    assert precision_setting("int8") == "INT8"
    assert precision_setting("nvfp4") == "NVFP4"
    assert precision_setting("mxfp4") == "MXFP4"
    assert precision_setting("int4") == "INT4"


def test_runtime_exports_publishes_precision():
    assert "precision" in RuntimeExports.__dataclass_fields__
