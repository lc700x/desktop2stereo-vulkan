"""Python OpenXR runtime with Vulkan as the default graphics binding.

Keep the presenter import lazy.  GUI-only imports such as
``xr_viewer.settings_menu`` must not initialize the runtime export graph (and
therefore must not fail just because a previously selected display is
currently disconnected).
"""

import ctypes
import os

__all__ = ["OpenXrVulkanPresenter"]


def drop_ignored_api_layer_path() -> None:
    """Call after ``import xr`` and before the first OpenXR loader call.

    pyopenxr sets ``XR_API_LAYER_PATH`` on import.  An elevated process's loader
    ignores it and logs an ERROR, so remove it there.
    """

    if os.name == "nt" and ctypes.windll.shell32.IsUserAnAdmin():
        os.environ.pop("XR_API_LAYER_PATH", None)


def __getattr__(name: str):
    if name == "OpenXrVulkanPresenter":
        from .core_openxr_vulkan import OpenXrVulkanPresenter

        return OpenXrVulkanPresenter
    raise AttributeError(name)
