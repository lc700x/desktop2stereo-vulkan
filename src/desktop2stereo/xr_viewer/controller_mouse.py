from __future__ import annotations

from typing import ClassVar


class ControllerMouseGestureRouter:
    """Route XR trigger and right-face-button holds to desktop mouse buttons."""

    _BUTTONS: ClassVar[dict[str, str]] = {
        "left_trigger": "right",
        "right_trigger": "left",
        "right_a": "left",
        "right_b": "right",
    }
    _DRAG_SECONDS = 0.35

    def __init__(self) -> None:
        self._states = {name: "idle" for name in self._BUTTONS}
        self._pressed_at = {name: 0.0 for name in self._BUTTONS}
        self._targets = {name: False for name in self._BUTTONS}
        self._owners = {"left": set(), "right": set()}

    @property
    def active(self) -> bool:
        return any(state in {"pressed", "dragging"} for state in self._states.values())

    def held(self, source: str) -> bool:
        return self._states[source] in {"pressed", "dragging"}

    @staticmethod
    def _send_button(button: str, down: bool, send_mouse) -> None:
        send_mouse(button, down)

    def _remove_owner(self, source: str, send_mouse, physical_down) -> None:
        button = self._BUTTONS[source]
        owners = self._owners[button]
        if source not in owners:
            return
        owners.remove(source)
        if not owners and not physical_down(button):
            self._send_button(button, False, send_mouse)

    def cancel(self, send_mouse, physical_down, *, preserve_held: bool = True) -> None:
        """Release injected holds and ignore controls still held during takeover."""
        active = {name for name, state in self._states.items() if state in {"pressed", "dragging", "ignored"}}
        for source in tuple(self._owners["left"] | self._owners["right"]):
            self._remove_owner(source, send_mouse, physical_down)
        for source in self._BUTTONS:
            self._states[source] = "ignored" if preserve_held and source in active else "idle"
            self._targets[source] = False
            self._pressed_at[source] = 0.0

    def ignore_until_release(self, sources: set[str], send_mouse, physical_down) -> None:
        for source in sources:
            if self._states[source] == "dragging":
                self._remove_owner(source, send_mouse, physical_down)
            self._states[source] = "ignored"
            self._targets[source] = False
            self._pressed_at[source] = 0.0

    def update(
        self,
        *,
        pressed: dict[str, bool],
        target_valid: dict[str, bool],
        cursor_uv: dict[str, tuple[float, float] | None],
        now: float,
        move_cursor,
        send_mouse,
        physical_down,
        blocked: bool = False,
        blocked_sources: set[str] | None = None,
        ab_chord: bool = False,
        touch_active: bool = False,
    ) -> bool:
        """Update all gestures; return whether desktop-target A/B suppress shortcuts."""
        if blocked:
            self.cancel(send_mouse, physical_down)
            for source in self._BUTTONS:
                if pressed.get(source, False):
                    self._states[source] = "ignored"
            return any(pressed.get(source, False) for source in ("right_a", "right_b"))

        suppressed_face_button = False
        blocked_sources = blocked_sources or set()
        for source, button in self._BUTTONS.items():
            is_pressed = bool(pressed.get(source, False))
            if touch_active and source.endswith("trigger"):
                is_pressed = False
            if ab_chord and source in {"right_a", "right_b"}:
                is_pressed = False
            state = self._states[source]
            if source in blocked_sources:
                if state == "dragging":
                    self._remove_owner(source, send_mouse, physical_down)
                self._states[source] = "ignored" if is_pressed else "idle"
                self._targets[source] = False
                self._pressed_at[source] = 0.0
                if is_pressed and source in {"right_a", "right_b"}:
                    suppressed_face_button = True
                continue
            newly_started = False

            if state in {"ignored", "offscreen"}:
                if not is_pressed:
                    self._states[source] = "idle"
                elif source in {"right_a", "right_b"} and state == "ignored":
                    suppressed_face_button = True
                continue

            if state == "idle" and is_pressed:
                valid_target = bool(target_valid.get(source, False))
                self._targets[source] = valid_target
                if not valid_target:
                    self._states[source] = "offscreen"
                    continue
                self._states[source] = "pressed"
                self._pressed_at[source] = now
                newly_started = True
                uv = cursor_uv.get(source)
                if uv is not None:
                    move_cursor(uv)
                if not self._owners[button]:
                    self._send_button(button, True, send_mouse)
                    self._send_button(button, False, send_mouse)

            state = self._states[source]
            if (
                source in {"right_a", "right_b"}
                and self._targets[source]
                and (is_pressed or state == "pressed")
            ):
                suppressed_face_button = True

            if state in {"pressed", "dragging"} and self._targets[source]:
                uv = cursor_uv.get(source)
                if is_pressed and uv is not None and not newly_started:
                    move_cursor(uv)
                if (
                    is_pressed
                    and state == "pressed"
                    and now - self._pressed_at[source] >= self._DRAG_SECONDS
                ):
                    was_empty = not self._owners[button]
                    self._owners[button].add(source)
                    if was_empty:
                        self._send_button(button, True, send_mouse)
                    self._states[source] = "dragging"
                elif not is_pressed:
                    if state == "dragging":
                        self._remove_owner(source, send_mouse, physical_down)
                    self._states[source] = "idle"
                    self._targets[source] = False
                    if source in {"right_a", "right_b"}:
                        suppressed_face_button = True

        return suppressed_face_button
