"""Dropdown menus register their items once the window is visible.

Flet only makes a PopupMenuButton's options clickable after its items have been
pushed to the running client. Property updates issued while the window is still
hidden may not register, so CompactDropdown exposes an explicit refresh and the
GUI calls it right after the window becomes visible.
"""

from __future__ import annotations

import flet as ft
from gui.controls import CompactDropdown
from path_config import APP_ROOT

GUI_SOURCE = APP_ROOT / "gui" / "gui.py"


def test_compact_dropdown_refresh_reassigns_items_and_updates_content() -> None:
    dropdown = CompactDropdown(options=["FP16", "FP32"], value="FP16")
    button = dropdown.content
    assert isinstance(button, ft.PopupMenuButton)

    original_items = button.items
    updates = {"dropdown": 0, "button": 0}

    dropdown.update = lambda: updates.__setitem__("dropdown", updates["dropdown"] + 1)
    button.update = lambda: updates.__setitem__("button", updates["button"] + 1)

    dropdown.refresh()

    # Items are rebuilt and re-assigned so the client re-registers them.
    assert button.items is not original_items
    assert [item.data for item in button.items] == ["FP16", "FP32"]
    # Both the PopupMenuButton content and the dropdown get an explicit update.
    assert updates == {"dropdown": 1, "button": 1}


def test_gui_refreshes_dropdowns_after_window_visible() -> None:
    source = GUI_SOURCE.read_text(encoding="utf-8")
    visible_index = source.index("self.page.window.visible = True")
    refresh_index = source.index("dropdown.refresh()", visible_index)
    precision_index = source.index("self._refresh_precision_options()")

    assert refresh_index < precision_index
