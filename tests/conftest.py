"""Pytest collection hooks shared by the test suite.

pyopenxr's ``xr`` package raises ``NotImplementedError`` at import time on
platforms without an OpenXR loader (macOS/Darwin). The exception is not an
``ImportError``, so ``try: import xr except ImportError`` guards inside
``xr_viewer`` modules cannot catch it and top-level test imports of
``xr_viewer.core_openxr_vulkan`` crash during collection.

OpenXR/XR headsets are not a tested runtime mode on those platforms, so the
XR test files are excluded from collection entirely when the loader is
missing instead of failing the whole run.
"""

try:
    import xr  # noqa: F401
except Exception:
    collect_ignore_glob = ["test_xr_*.py", "test_openxr_*.py"]
