import ctypes
from types import SimpleNamespace

import pytest

from viewer import window_control


pytestmark = pytest.mark.skipif(
    window_control.OS_NAME != "Windows",
    reason="Windows display-affinity API",
)


@pytest.fixture(autouse=True)
def isolate_cursor_suppression_owners(monkeypatch):
    monkeypatch.setattr(window_control, "_cursor_suppression_windows", set(), raising=False)


@pytest.fixture
def same_cursor_monitor(monkeypatch):
    monkeypatch.setattr(window_control.user32, "GetCursorPos", lambda _point: True)
    monkeypatch.setattr(window_control.user32, "MonitorFromPoint", lambda _point, _flags: 1)
    monkeypatch.setattr(window_control.user32, "MonitorFromWindow", lambda _hwnd, _flags: 1)


def test_hide_window_from_capture_uses_full_native_hwnd(monkeypatch):
    hwnd = 0x123456789ABC
    calls = []

    monkeypatch.setattr(
        window_control.glfw,
        "get_win32_window",
        lambda _window: hwnd,
    )
    monkeypatch.setattr(
        window_control,
        "SetWindowDisplayAffinity",
        lambda native_hwnd, affinity: calls.append(
            (native_hwnd, affinity)
        )
        or True,
    )

    assert window_control.hide_window_from_capture(object()) is True
    assert calls == [
        (hwnd, window_control.WDA_EXCLUDEFROMCAPTURE),
    ]


def test_set_hwnd_capture_affinity_accepts_raw_hwnd(monkeypatch):
    hwnd = 0x123456789ABC
    calls = []
    monkeypatch.setattr(
        window_control,
        "SetWindowDisplayAffinity",
        lambda native_hwnd, affinity: calls.append((native_hwnd, affinity)) or True,
    )

    assert window_control.set_hwnd_capture_affinity(
        hwnd,
        window_control.WDA_EXCLUDEFROMCAPTURE,
    )
    assert calls == [(hwnd, window_control.WDA_EXCLUDEFROMCAPTURE)]


def test_capture_affinity_api_declares_windows_types():
    from ctypes import wintypes

    assert window_control.SetWindowDisplayAffinity.argtypes == [
        wintypes.HWND,
        wintypes.DWORD,
    ]
    assert window_control.SetWindowDisplayAffinity.restype is wintypes.BOOL


def test_live_same_monitor_cursor_uses_full_source_uv_across_half_sbs_eyes(monkeypatch):
    client_origin = (1000, 2000)

    def client_to_screen(_hwnd, point_ref):
        point = point_ref._obj
        point.x, point.y = client_origin
        return True

    def get_client_rect(_hwnd, rect_ref):
        rect = rect_ref._obj
        rect.left, rect.top, rect.right, rect.bottom = 0, 0, 200, 100
        return True

    monkeypatch.setattr(
        window_control,
        "user32",
        SimpleNamespace(ClientToScreen=client_to_screen, GetClientRect=get_client_rect),
    )
    snapshot = SimpleNamespace(width=1, height=1, hotspot_x=3, hotspot_y=4)
    eyes = ((0, 0, 100, 100), (100, 0, 200, 100))
    rects = [
        window_control.cursor_overlay_rects(
            1,
            eyes,
            snapshot,
            (client_origin[0] + x, client_origin[1] + 25),
            "Half-SBS",
            source_cursor_coordinates=True,
        )
        for x in (50, 100, 150)
    ]

    assert rects == [
        ((22, 21, 1, 1), (122, 21, 1, 1)),
        ((47, 21, 1, 1), (147, 21, 1, 1)),
        ((72, 21, 1, 1), (172, 21, 1, 1)),
    ]


def test_non_source_half_sbs_cursor_keeps_eye_local_mapping(monkeypatch):
    def client_to_screen(_hwnd, point_ref):
        point_ref._obj.x, point_ref._obj.y = 1000, 2000
        return True

    def get_client_rect(_hwnd, rect_ref):
        rect_ref._obj.left, rect_ref._obj.top = 0, 0
        rect_ref._obj.right, rect_ref._obj.bottom = 200, 100
        return True

    monkeypatch.setattr(
        window_control,
        "user32",
        SimpleNamespace(ClientToScreen=client_to_screen, GetClientRect=get_client_rect),
    )
    snapshot = SimpleNamespace(width=1, height=1, hotspot_x=3, hotspot_y=4)

    rects = window_control.cursor_overlay_rects(
        1,
        ((0, 0, 100, 100), (100, 0, 200, 100)),
        snapshot,
        (1050, 2025),
        "Half-SBS",
    )

    assert rects == ((47, 21, 1, 1), (147, 21, 1, 1))


def test_cursor_bitmap_size_uses_full_color_height_and_half_monochrome_mask():
    color = SimpleNamespace(hbmColor=1)
    monochrome = SimpleNamespace(hbmColor=None)
    bitmap = SimpleNamespace(bmWidth=48, bmHeight=64)

    assert window_control._cursor_bitmap_size(color, bitmap) == (48, 64)
    assert window_control._cursor_bitmap_size(monochrome, bitmap) == (48, 32)


@pytest.mark.parametrize(
    ("mode", "expected_size"),
    [
        ("Half-SBS", (24, 32)),
        ("Full-SBS", (48, 32)),
        ("Half-TAB", (48, 16)),
        ("Full-TAB", (48, 32)),
    ],
)
def test_cursor_eye_size_matches_stereo_packing(mode, expected_size):
    assert window_control._cursor_eye_size(48, 32, mode) == expected_size


def test_draw_icon_ex_declares_user32_types():
    from ctypes import wintypes

    assert window_control.user32.DrawIconEx.argtypes == [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HICON,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
        wintypes.HBRUSH,
        wintypes.DWORD,
    ]
    assert window_control.user32.DrawIconEx.restype is wintypes.BOOL


@pytest.mark.parametrize(
    ("hide_cursor_overlay", "expected_cursor_mode"),
    [
        (True, 0x00034003),
        (False, 0x00034001),
    ],
)
def test_mouse_passthrough_hides_and_restores_the_window_cursor(
    monkeypatch,
    hide_cursor_overlay,
    expected_cursor_mode,
    same_cursor_monitor,
):
    window = object()
    calls = []
    monkeypatch.setattr(window_control.glfw, "get_win32_window", lambda _window: 123)
    monkeypatch.setattr(window_control.glfw, "MOUSE_PASSTHROUGH", 7, raising=False)
    monkeypatch.setattr(window_control.glfw, "CURSOR", 8, raising=False)
    monkeypatch.setattr(window_control.glfw, "CURSOR_HIDDEN", 0x00034002, raising=False)
    monkeypatch.setattr(window_control.glfw, "CURSOR_NORMAL", 0x00034001, raising=False)
    monkeypatch.setattr(
        window_control,
        "_set_native_cursor_suppressed",
        lambda value: calls.append(("system", bool(value))),
    )
    monkeypatch.setattr(
        window_control.glfw,
        "set_input_mode",
        lambda target, attr, mode: calls.append(("cursor", target, attr, mode)),
    )
    monkeypatch.setattr(
        window_control.glfw,
        "set_window_attrib",
        lambda target, attr, value: calls.append(("passthrough", target, attr, value)),
    )

    assert window_control.set_window_mouse_passthrough(
        window,
        True,
        hide_cursor_overlay=hide_cursor_overlay,
    )
    expected = [
        ("passthrough", window, 7, 1),
        ("cursor", window, 8, expected_cursor_mode),
        ("system", bool(hide_cursor_overlay)),
    ]
    assert calls == expected


def test_mouse_passthrough_hides_and_restores_the_system_cursor_scheme(monkeypatch, same_cursor_monitor):
    window = object()
    calls = []
    monkeypatch.setattr(window_control.glfw, "get_win32_window", lambda _window: 123)
    monkeypatch.setattr(window_control.glfw, "MOUSE_PASSTHROUGH", 7, raising=False)
    monkeypatch.setattr(window_control.glfw, "CURSOR", 8, raising=False)
    monkeypatch.setattr(
        window_control,
        "_set_native_cursor_suppressed",
        lambda value: calls.append(("system_sized", bool(value))),
    )
    monkeypatch.setattr(window_control.glfw, "set_input_mode", lambda *_args: None)
    monkeypatch.setattr(window_control.glfw, "set_window_attrib", lambda *_args: None)

    assert window_control.set_window_mouse_passthrough(
        window, True, hide_cursor_overlay=True
    )
    assert window_control.set_window_mouse_passthrough(
        window, False, hide_cursor_overlay=False
    )
    assert calls == [
        ("system_sized", True),
        ("system_sized", False),
    ]


def test_cursor_suppression_replaces_system_cursor_images_for_overlay(monkeypatch):
    calls = []
    monkeypatch.setattr(window_control, "_cursor_hidden", False)
    monkeypatch.setattr(window_control, "_hide_calls", 0)
    monkeypatch.setattr(window_control, "_cursor_originals", {})
    monkeypatch.setattr(window_control, "_cursor_clones", {})
    monkeypatch.setattr(window_control, "_cursor_handle_map", {})
    monkeypatch.setattr(
        window_control,
        "LoadCursorW",
        lambda _instance, cursor_id: int(cursor_id.value),
    )
    monkeypatch.setattr(window_control, "CreateCursor", lambda *_args: 999)
    monkeypatch.setattr(
        window_control,
        "SetSystemCursor",
        lambda handle, cursor_id: calls.append(("set", handle, int(cursor_id))) or True,
    )
    monkeypatch.setattr(
        window_control,
        "ShowCursor",
        lambda visible: calls.append(("show", bool(visible))) or (-1 if not visible else 0),
    )
    monkeypatch.setattr(
        window_control,
        "user32",
        SimpleNamespace(
            CopyIcon=lambda handle: int(handle) + 1000,
            DestroyIcon=lambda handle: calls.append(("destroy", int(handle))) or True,
        ),
    )

    window_control._set_native_cursor_suppressed(True)
    assert window_control.native_cursor_suppressed() is True
    assert sum(call[0] == "set" for call in calls) == len(window_control.SYSTEM_CURSOR_IDS)
    assert all(call[1] == 999 for call in calls if call[0] == "set")
    window_control._set_native_cursor_suppressed(True)
    assert sum(call[0] == "set" for call in calls) == len(window_control.SYSTEM_CURSOR_IDS)
    window_control._set_native_cursor_suppressed(False)
    assert window_control.native_cursor_suppressed() is False
    assert sum(call[0] == "set" for call in calls) == 2 * len(window_control.SYSTEM_CURSOR_IDS)


def test_restore_native_cursor_suppression_recovers_invisible_scheme(monkeypatch):
    calls = []

    monkeypatch.setattr(window_control, "_cursor_suppression_windows", {123})
    monkeypatch.setattr(
        window_control,
        "_set_native_cursor_suppressed",
        lambda hidden: calls.append(("owned", bool(hidden))),
    )
    monkeypatch.setattr(
        window_control.user32,
        "GetCursorInfo",
        lambda _info: calls.append(("queried", 0)) or True,
        raising=False,
    )
    monkeypatch.setattr(
        window_control,
        "ShowCursor",
        lambda visible: calls.append(("show", bool(visible))) or 0,
    )
    monkeypatch.setattr(
        window_control.user32,
        "SystemParametersInfoW",
        lambda action, size, value, flags: calls.append(
            ("reload_scheme", action, flags)
        )
        or True,
        raising=False,
    )

    window_control.restore_native_cursor_suppression(force=True)

    assert calls[0] == ("owned", False)
    assert ("show", True) in calls
    assert ("reload_scheme", 0x0057, 0) in calls


def test_overlay_registers_only_its_two_capture_excluded_windows(monkeypatch):
    overlay = object.__new__(window_control.StereoCursorOverlay)
    overlay.window_handles = [11, 22]
    calls = []
    monkeypatch.setattr(
        window_control,
        "set_hwnd_capture_affinity",
        lambda hwnd, affinity: calls.append((hwnd, affinity)) or True,
    )

    overlay.update_capture_policy()

    assert calls == []


@pytest.mark.parametrize("monitor", [1, 2, 0])
def test_native_cursor_is_hidden_only_on_registered_output_monitors(monkeypatch, monitor):
    calls = []
    monkeypatch.setattr(window_control, "_cursor_suppression_windows", {123}, raising=False)
    monkeypatch.setattr(window_control.user32, "GetCursorPos", lambda _point: True)
    monkeypatch.setattr(window_control.user32, "MonitorFromPoint", lambda _point, _flags: monitor)
    monkeypatch.setattr(window_control.user32, "MonitorFromWindow", lambda _hwnd, _flags: 1)
    monkeypatch.setattr(window_control, "_set_native_cursor_suppressed", calls.append)

    window_control.update_native_cursor_suppression()

    assert calls == [monitor == 1]


def test_native_cursor_monitor_detection_preserves_negative_desktop_coordinates(monkeypatch):
    from ctypes import wintypes

    def position(point):
        value = ctypes.cast(point, ctypes.POINTER(wintypes.POINT)).contents
        value.x, value.y = -1920, -100
        return True

    def monitor(point, flags):
        assert (point.x, point.y, flags) == (-1920, -100, 0)
        return 7

    calls = []
    monkeypatch.setattr(window_control, "_cursor_suppression_windows", {123}, raising=False)
    monkeypatch.setattr(window_control.user32, "GetCursorPos", position)
    monkeypatch.setattr(window_control.user32, "MonitorFromPoint", monitor)
    monkeypatch.setattr(window_control.user32, "MonitorFromWindow", lambda _hwnd, _flags: 7)
    monkeypatch.setattr(window_control, "_set_native_cursor_suppressed", calls.append)

    window_control.update_native_cursor_suppression()

    assert calls == [True]


def test_failed_cursor_position_query_does_not_change_visibility(monkeypatch):
    monkeypatch.setattr(window_control, "_cursor_suppression_windows", {123}, raising=False)
    monkeypatch.setattr(window_control.user32, "GetCursorPos", lambda _point: False)
    monkeypatch.setattr(
        window_control, "_set_native_cursor_suppressed",
        lambda _hidden: pytest.fail("visibility changed without a cursor position"),
    )

    window_control.update_native_cursor_suppression()


def test_cursor_suppression_tracks_each_window_without_restoring_another_owner(monkeypatch):
    window = object()
    hwnd = [123]
    calls = []
    owners = set()
    monkeypatch.setattr(window_control, "_cursor_suppression_windows", owners, raising=False)
    monkeypatch.setattr(window_control.glfw, "get_win32_window", lambda _window: hwnd[0])
    monkeypatch.setattr(window_control.glfw, "MOUSE_PASSTHROUGH", 7, raising=False)
    monkeypatch.setattr(window_control.glfw, "set_input_mode", lambda *_args: None)
    monkeypatch.setattr(window_control.glfw, "set_window_attrib", lambda *_args: None)
    monkeypatch.setattr(window_control.user32, "GetCursorPos", lambda _point: True)
    monkeypatch.setattr(window_control.user32, "MonitorFromPoint", lambda _point, _flags: 1)
    monkeypatch.setattr(window_control.user32, "MonitorFromWindow", lambda _hwnd, _flags: 1)
    monkeypatch.setattr(window_control, "_set_native_cursor_suppressed", calls.append)

    assert window_control.set_window_mouse_passthrough(window, True, hide_cursor_overlay=True)
    hwnd[0] = 456
    assert window_control.set_window_mouse_passthrough(window, True, hide_cursor_overlay=True)
    assert owners == {123, 456}
    assert window_control.set_window_mouse_passthrough(window, False)
    assert owners == {123}
    hwnd[0] = 123
    assert window_control.set_window_mouse_passthrough(window, False)

    assert owners == set()
    assert calls == [True, True, True, False]
