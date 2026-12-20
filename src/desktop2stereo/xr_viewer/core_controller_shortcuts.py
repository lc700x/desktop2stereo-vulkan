from __future__ import annotations

import time


class CoreControllerShortcutsMixin:
    """Renderer-independent legacy controller shortcut state machine."""

    _SHORTCUT_LONG_SECONDS = 1.0
    _Y_DOUBLE_TAP_SECONDS = 3.0
    _MENU_SHORT_MAX_SECONDS = 0.6
    _CONTROLLER_TOGGLE_SECONDS = 5.0
    _TRIGGER_PRESS_THRESHOLD = 0.7
    _TRIGGER_RELEASE_THRESHOLD = 0.3

    def _init_controller_shortcuts(self) -> None:
        self._shortcut_last = {
            "menu": False,
            "a": False,
            "b": False,
            "x": False,
            "y": False,
            "left_stick": False,
            "right_stick": False,
        }
        self._shortcut_pressed_at = {name: 0.0 for name in self._shortcut_last}
        self._shortcut_long_fired = {name: False for name in self._shortcut_last}
        self._shortcut_y_last_short_at = 0.0
        self._shortcut_y_double_pending = False
        self._controller_input_disabled = False
        self._controller_toggle_started_at: float | None = None
        self._controller_toggle_wait_for_release = False

    def _shortcut_time(self) -> float:
        frame_now = float(getattr(self, "_frame_now", 0.0) or 0.0)
        return frame_now if frame_now > 0.0 else time.perf_counter()

    def _emit_controller_shortcut(self, action: str, **values) -> None:
        dispatcher = getattr(self, "_dispatch_controller_shortcut", None)
        if callable(dispatcher):
            dispatcher(action, **values)

    def _reset_controller_toggle_timer(self) -> None:
        self._controller_toggle_started_at = None

    def _update_controller_input_toggle(self) -> bool:
        """Consume the simultaneous trigger chord and switch controller input."""
        left, right = self._controller_inputs
        left_trigger = float(left.get("trigger", 0.0) or 0.0)
        right_trigger = float(right.get("trigger", 0.0) or 0.0)
        both_pressed = (
            left_trigger >= self._TRIGGER_PRESS_THRESHOLD
            and right_trigger >= self._TRIGGER_PRESS_THRESHOLD
        )
        both_released = (
            left_trigger <= self._TRIGGER_RELEASE_THRESHOLD
            and right_trigger <= self._TRIGGER_RELEASE_THRESHOLD
        )

        if self._controller_toggle_wait_for_release:
            if both_released:
                self._controller_toggle_wait_for_release = False
            return True

        if both_pressed:
            now = self._shortcut_time()
            if self._controller_toggle_started_at is None:
                self._controller_toggle_started_at = now
            elif now - self._controller_toggle_started_at >= self._CONTROLLER_TOGGLE_SECONDS:
                self._controller_input_disabled = not self._controller_input_disabled
                self._controller_toggle_started_at = None
                self._controller_toggle_wait_for_release = True
                self._emit_controller_shortcut(
                    "controller_input_mode_changed",
                    disabled=self._controller_input_disabled,
                )
            return True

        self._reset_controller_toggle_timer()
        return bool(self._controller_input_disabled)

    @staticmethod
    def _shortcut_pressed(hand: dict[str, float], name: str) -> bool:
        return float(hand.get(name, 0.0) or 0.0) > 0.5

    def _update_short_long_button(
        self,
        name: str,
        pressed: bool,
        now: float,
        *,
        short_action: str,
        long_action: str | None,
        enabled: bool = True,
    ) -> None:
        was_pressed = self._shortcut_last[name]
        if pressed and not was_pressed:
            self._shortcut_pressed_at[name] = now
            self._shortcut_long_fired[name] = not enabled
        if pressed and not enabled:
            self._shortcut_long_fired[name] = True
        if (enabled and pressed and not self._shortcut_long_fired[name]
                and now - self._shortcut_pressed_at[name] >= self._SHORTCUT_LONG_SECONDS):
            if long_action is not None:
                self._emit_controller_shortcut(long_action)
            self._shortcut_long_fired[name] = True
        if (enabled and not pressed and was_pressed and not self._shortcut_long_fired[name]
                and (long_action is not None
                     or now - self._shortcut_pressed_at[name] < self._SHORTCUT_LONG_SECONDS)):
            self._emit_controller_shortcut(short_action)
        self._shortcut_last[name] = pressed

    def _update_x_shortcuts(self, pressed: bool, now: float) -> None:
        name = "x"
        was_pressed = self._shortcut_last[name]
        if pressed and not was_pressed:
            self._shortcut_pressed_at[name] = now
            self._shortcut_long_fired[name] = False
        if pressed and not self._shortcut_long_fired[name]:
            if now - self._shortcut_pressed_at[name] >= self._SHORTCUT_LONG_SECONDS:
                self._emit_controller_shortcut("toggle_environment_background")
                self._shortcut_long_fired[name] = True
        if not pressed and was_pressed and not self._shortcut_long_fired[name]:
            self._emit_controller_shortcut("toggle_keyboard")
        self._shortcut_last[name] = pressed

    def _update_y_shortcuts(self, pressed: bool, now: float) -> None:
        """Reset the screen on one tap; cycle the seat/preset on a double tap."""
        name = "y"
        was_pressed = self._shortcut_last[name]
        if pressed and not was_pressed:
            self._shortcut_pressed_at[name] = now
            self._shortcut_long_fired[name] = False
            self._shortcut_y_double_pending = (
                self._shortcut_y_last_short_at > 0.0
                and now - self._shortcut_y_last_short_at <= self._Y_DOUBLE_TAP_SECONDS
            )
        if (
            pressed
            and not self._shortcut_long_fired[name]
            and now - self._shortcut_pressed_at[name] >= self._SHORTCUT_LONG_SECONDS
        ):
            self._emit_controller_shortcut("reset_all_panel_positions")
            self._shortcut_long_fired[name] = True
            self._shortcut_y_last_short_at = 0.0
            self._shortcut_y_double_pending = False
        if not pressed and was_pressed:
            if self._shortcut_long_fired[name]:
                self._shortcut_y_last_short_at = 0.0
            elif self._shortcut_y_double_pending:
                self._emit_controller_shortcut("activate_seat_or_screen_preset")
                self._shortcut_y_last_short_at = now
            else:
                self._emit_controller_shortcut("reset_screen")
                self._shortcut_y_last_short_at = now
            self._shortcut_y_double_pending = False
        self._shortcut_last[name] = pressed

    def _update_stick_shortcut(
        self,
        hand: str,
        pressed: bool,
        grip_pressed: bool,
        now: float,
    ) -> None:
        name = f"{hand}_stick"
        was_pressed = self._shortcut_last[name]
        if pressed and not was_pressed:
            self._shortcut_pressed_at[name] = now
            self._shortcut_long_fired[name] = grip_pressed
            if grip_pressed:
                self._emit_controller_shortcut(
                    "toggle_stereo" if hand == "left" else "reset_depth"
                )
        if pressed and not grip_pressed and not self._shortcut_long_fired[name]:
            if now - self._shortcut_pressed_at[name] >= self._SHORTCUT_LONG_SECONDS:
                self._emit_controller_shortcut("cut" if hand == "left" else "enter")
                self._shortcut_long_fired[name] = True
        if not pressed and was_pressed and not self._shortcut_long_fired[name]:
            self._emit_controller_shortcut("copy" if hand == "left" else "paste")
        self._shortcut_last[name] = pressed

    def _handle_controller_shortcuts(
        self, *, controller_toggle_checked: bool = False
    ) -> None:
        """Translate controller snapshots into legacy semantic actions."""
        if (
            not controller_toggle_checked
            and self._update_controller_input_toggle()
        ):
            return
        left, right = self._controller_inputs
        now = self._shortcut_time()
        pressed = self._shortcut_pressed

        menu = pressed(left, "menu_button")
        menu_was_pressed = self._shortcut_last["menu"]
        if menu and not menu_was_pressed:
            self._shortcut_pressed_at["menu"] = now
            self._shortcut_long_fired["menu"] = False
        if menu and not self._shortcut_long_fired["menu"]:
            if now - self._shortcut_pressed_at["menu"] >= self._SHORTCUT_LONG_SECONDS:
                self._emit_controller_shortcut("reset_all_panel_positions")
                self._shortcut_long_fired["menu"] = True
        if not menu and menu_was_pressed:
            if (
                not self._shortcut_long_fired["menu"]
                and now - self._shortcut_pressed_at["menu"] < self._MENU_SHORT_MAX_SECONDS
            ):
                self._emit_controller_shortcut("cycle_status_panel")
            self._shortcut_long_fired["menu"] = False
        self._shortcut_last["menu"] = menu

        a = pressed(right, "a_button")
        b = pressed(right, "b_button")
        right_grip = pressed(right, "grip")
        normal_ab = (
            not (a and b)
            and not right_grip
            and not bool(getattr(self, "_controller_calibration_mode", False))
            and not bool(getattr(self, "_desktop_ab_shortcut_suppressed", False))
        )
        self._update_short_long_button(
            "a", a, now,
            short_action="toggle_screen_shape",
            long_action=None,
            enabled=normal_ab,
        )
        self._update_short_long_button(
            "b", b, now,
            short_action="toggle_passthrough",
            long_action="toggle_operation_guide",
            enabled=normal_ab,
        )
        self._update_y_shortcuts(pressed(left, "y_button"), now)
        self._update_x_shortcuts(pressed(left, "x_button"), now)

        left_stick = pressed(left, "stick_click")
        left_stick_reserved = (
            left_stick
            and pressed(left, "grip")
            and bool(getattr(self, "_keyboard_visible", False))
            and getattr(self, "_grip_target_l", None) == "keyboard"
        )
        if left_stick_reserved:
            self._shortcut_last["left_stick"] = True
            self._shortcut_long_fired["left_stick"] = True
        else:
            self._update_stick_shortcut(
                "left", left_stick, pressed(left, "grip"), now
            )
        self._update_stick_shortcut(
            "right", pressed(right, "stick_click"), right_grip, now
        )
