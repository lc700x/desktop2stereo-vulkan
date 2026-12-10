from __future__ import annotations

from xr_viewer.controller_mouse import ControllerMouseGestureRouter


class MouseHost:
    def __init__(self) -> None:
        self.router = ControllerMouseGestureRouter()
        self.events: list[tuple] = []
        self.cursor: list[tuple[float, float]] = []
        self.physical_down: set[str] = set()

    def send(self, button: str, pressed: bool) -> None:
        self.events.append((button, pressed))

    def update(self, *, held=(), valid=(), cursor=None, now=0.0, **kwargs) -> bool:
        held, valid = set(held), set(valid)
        uv = cursor or (0.5, 0.5)
        return self.router.update(
            pressed={key: key in held for key in self.router._BUTTONS},
            target_valid={key: key in valid for key in self.router._BUTTONS},
            cursor_uv={key: uv if key in valid else None for key in self.router._BUTTONS},
            now=now,
            move_cursor=self.cursor.append,
            send_mouse=self.send,
            physical_down=lambda button: button in self.physical_down,
            **kwargs,
        )


def test_a_and_b_click_and_drag_use_left_and_right_mouse_buttons() -> None:
    for source, button in (("right_a", "left"), ("right_b", "right")):
        host = MouseHost()
        assert host.update(held={source}, valid={source}, now=1.0)
        host.update(now=1.2)
        assert host.events == [(button, True), (button, False)]

        host = MouseHost()
        host.update(held={source}, valid={source}, now=1.0)
        host.update(held={source}, valid={source}, now=1.35)
        assert host.events == [(button, True), (button, False), (button, True)]
        host.update(now=1.4)
        assert host.events[-1] == (button, False)


def test_desktop_target_is_latched_for_the_full_gesture() -> None:
    host = MouseHost()
    host.update(held={"right_a"}, valid={"right_a"}, now=1.0)
    host.update(held={"right_a"}, now=1.35)
    assert host.events[-1] == ("left", True)
    assert host.router._states["right_a"] == "dragging"
    host.update(now=1.4)
    assert host.events[-1] == ("left", False)


def test_overlapping_trigger_and_a_share_left_button_release_ownership() -> None:
    host = MouseHost()
    host.update(held={"right_trigger"}, valid={"right_trigger"}, now=1.0)
    host.update(held={"right_trigger", "right_a"}, valid={"right_a"}, now=1.1)
    host.update(held={"right_trigger", "right_a"}, valid={"right_a"}, now=1.46)
    assert host.events == [
        ("left", True), ("left", False),
        ("left", True), ("left", False), ("left", True),
    ]
    host.update(held={"right_a"}, valid={"right_a"}, now=1.5)
    assert host.events[-1] == ("left", True)
    host.update(now=1.6)
    assert host.events[-1] == ("left", False)


def test_cancel_releases_drag_and_ignores_input_until_release() -> None:
    host = MouseHost()
    host.update(held={"right_a"}, valid={"right_a"}, now=1.0)
    host.update(held={"right_a"}, valid={"right_a"}, now=1.35)
    host.update(held={"right_a"}, blocked=True, now=1.4)
    assert host.events[-1] == ("left", False)
    host.update(held={"right_a"}, valid={"right_a"}, now=2.0)
    assert host.events[-1] == ("left", False)
    host.update(now=2.1)
    host.update(held={"right_a"}, valid={"right_a"}, now=2.2)
    assert host.events[-2:] == [("left", True), ("left", False)]


def test_ui_takeover_cancels_a_drag_until_the_button_is_released() -> None:
    host = MouseHost()
    host.update(held={"right_a"}, valid={"right_a"}, now=1.0)
    host.update(held={"right_a"}, valid={"right_a"}, now=1.35)
    host.update(
        held={"right_a"},
        valid={"right_a"},
        blocked_sources={"right_a"},
        now=1.4,
    )
    assert host.events[-1] == ("left", False)
    host.update(held={"right_a"}, valid={"right_a"}, now=1.5)
    assert host.events[-1] == ("left", False)
    host.update(now=1.6)
    host.update(held={"right_a"}, valid={"right_a"}, now=1.7)
    assert host.events[-2:] == [("left", True), ("left", False)]


def test_physical_input_takeover_does_not_release_a_physical_mouse_hold() -> None:
    host = MouseHost()
    host.update(held={"right_a"}, valid={"right_a"}, now=1.0)
    host.update(held={"right_a"}, valid={"right_a"}, now=1.35)
    host.physical_down.add("left")
    host.router.cancel(host.send, lambda button: button in host.physical_down)
    assert host.events[-1] == ("left", True)
    host.update(held={"right_a"}, valid={"right_a"}, now=1.5)
    assert host.events[-1] == ("left", True)
    host.update(now=1.6)
    host.physical_down.clear()


def test_ab_chord_has_priority_and_offscreen_a_does_not_click() -> None:
    host = MouseHost()
    host.update(
        held={"right_a", "right_b"},
        valid={"right_a", "right_b"},
        ab_chord=True,
        now=1.0,
    )
    assert host.events == []


def test_offscreen_face_buttons_do_not_route_mouse_and_a_long_press_is_suppressed_by_shortcut_layer() -> None:
    host = MouseHost()
    host.update(held={"right_a"}, now=1.0)
    host.update(held={"right_a"}, now=2.1)
    host.update(now=2.2)
    assert host.events == []
    host.update(now=1.1)
    host.update(held={"right_a"}, now=1.2)
    host.update(now=1.3)
    assert host.events == []
