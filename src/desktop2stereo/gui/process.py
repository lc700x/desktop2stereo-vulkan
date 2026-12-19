"""GUI Process Mixin — subprocess lifecycle, ESC monitoring, URL actions."""
import os
import re
import sys
import base64
import time
import asyncio
import ctypes
import datetime
import json
import logging
import math
import platform
import queue
import subprocess
import traceback
import uuid
import flet as ft
from utils import OS_NAME, DEFAULT_PORT, shutdown_event, read_yaml
from . import devices as devices_module
from .config import (
    DEFAULTS,
    DEFAULT_MODEL_LIST,
    default_base_depth_model,
    default_coreml_enabled,
    save_gui_yaml as save_yaml,
)
from .paths import (
    BASE_DIR,
    DIAG_LOG,
    GUI_ACTIVATION_FILE,
    GUI_LOCK_FILE,
    GUI_PID_FILE,
    LAUNCHER_STDERR_LOG,
    LAUNCHER_STDOUT_LOG,
    LOG_DIR,
    LOG_FILE,
    STOP_REQUEST_FILE,
    RUNTIME_LOCK_FILE,
    RUNTIME_PID_FILE,
    STREAM_CALIBRATION_PROFILE_FILE,
    STREAM_CALIBRATION_STATE_FILE,
)
from .capture_sources import get_primary_monitor_index, list_windows
from .controls import S
from .localization import UI_MESSAGES, translate_status
from .log_handler import GuiLogHandler
from utils.logging_setup import _NoisyThirdPartyDebugFilter
from utils.run_mode import (
    is_local_same_monitor_3d_mode,
    target_fps_setting_key,
)
from streaming.stream_calibration import (
    build_calibration_fingerprint,
    calibration_fingerprint_matches,
    limited_profile_meets_resolution_floor,
    minimum_bitrate_for_resolution,
    recommended_crf_for_bitrate,
)
from streaming.stream_session import supports_network_calibration


def _configure_settings_read_path(child_env):
    """Make the runtime child read the same settings file the GUI just saved."""
    settings_path = str(child_env.get("D2S_SETTINGS_WRITE_PATH", "") or "").strip()
    if settings_path:
        child_env["D2S_SETTINGS_READ_PATH"] = settings_path


# ── module-level console helpers ──

_NOISY_CONSOLE_PREFIXES = (
    "[NativeUtil] sogou_native_util_pc loaded successfully",
    "[warmup] same version",
    "[INFO] [flet] Session was garbage collected:",
)
_DEBUG_CONSOLE_PREFIXES = (
    "[debug]",
    "debug:",
)
_FLET_LOGGER_NAMES = ("flet", "flet_desktop", "flet_controls", "flet_transport")
_FLET_MESSAGE_PREFIXES = ("[flet]", "[flet_desktop]", "[flet_controls]", "[flet_transport]")
_PROGRESS_PERCENT_RE = re.compile(r"(?P<percent>\d{1,3}(?:\.\d+)?)%")
_TQDM_AMOUNT_RE = re.compile(r"\|\s*(?P<completed>[^/\[\]|]+)\s*/\s*(?P<total>[^\[\]|]+)")
_TQDM_TIMING_RE = re.compile(r"\[(?P<elapsed>[^<,\]]+)(?:<(?P<eta>[^,\]]+))?(?:,\s*(?P<speed>[^\]]+))?\]")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_VULKAN_DESCRIPTOR_DETAIL_RE = re.compile(
    r"^Descriptor set \(handle=\d+\) binding=\d+ was set between begin/endRenderPass$"
)
_MEDIAMTX_LEVEL_RE = re.compile(
    r"^\[MediaMTX\].*?\s(?P<level>INF|WAR|ERR|DBG)\s"
)
_FILAMENT_FRAME_DETAIL_RE = re.compile(
    r"^\[FilamentBridge\] (?:"
    r"acquired eye=\d+ index=\d+ image=\w+ result=1|"
    r"begin eye=\d+ renderer=\w+ swapchain=\w+ active=1|"
    r"end eye=\d+"
    r")$"
)
_LOG_FILE_LINE_RE = re.compile(r"^\[(?P<asctime>\d\d:\d\d:\d\d)\] \[(?P<level>[A-Z]+)\] \[(?P<name>[^\]]+)\] (?P<message>.*)$")
_LEGACY_LOG_FILE_LINE_RE = re.compile(r"^\[(?P<asctime>\d\d:\d\d:\d\d)\] \[(?P<name>[^\]]+)\] (?P<message>.*)$")
_PROGRESS_PREFIX = "[D2S_PROGRESS] "
_STATUS_PREFIX = "[D2S_STATUS] "
_BACKEND_STATUS_PREFIX = "[D2S_BACKEND_STATUS] "
_DISPLAY_REFRESH_WARNING_PREFIX = "[D2S_DISPLAY_REFRESH_WARNING] "
_TCL_SHUTDOWN_NOISE_MARKER = "tcl_asyncdelete: async handler deleted by the wrong thread"
_MIGRAPHX_QUICK_TUNING_WARNING = (
    "per-problem quick tuning does not represent the current problem's "
)
_TCL_SHUTDOWN_STACK_RE = re.compile(r"^0x[0-9a-f]+(?:,|\s)", re.IGNORECASE)
_ASYNCIO_SHUTDOWN_UNRAISABLE_MODULES = (
    "asyncio.base_subprocess",
    "asyncio.proactor_events",
)
_ASYNCIO_SHUTDOWN_UNRAISABLE_MESSAGES = (
    "Event loop is closed",
    "I/O operation on closed pipe",
)
_GRACEFUL_PROCESS_STOP_TIMEOUT_S = 8.0
_asyncio_shutdown_noise_filter_installed = False
_console_logging_installed = False
_gui_log_handler = None
_file_log_handler = None
logger = logging.getLogger(__name__)
status_logger = logging.getLogger("status")
child_logger = logging.getLogger("child")


def _save_run_completion_flags(settings_path: str) -> tuple[bool, str]:
    """Clear one-shot compile flags without clobbering child-runtime changes."""
    import yaml

    from .config import _settings_write_path

    # Resolve the GUI write destination before either reading or merging. The
    # child read override belongs to its environment and may differ here.
    settings_path = os.fspath(_settings_write_path(settings_path))
    try:
        with open(settings_path, "rb") as stream:
            payload = stream.read()
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = payload.decode("gbk")
        settings = yaml.safe_load(text) or {}
    except FileNotFoundError:
        settings = {}
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        return False, str(exc)
    if not isinstance(settings, dict):
        settings = {}
    for key in (
        "Recompile TensorRT",
        "Recompile MIGraphX",
        "Recompile CoreML",
        "Recompile OpenVINO",
    ):
        settings[key] = False
    return save_yaml(settings_path, settings)


class FirewallProbeError(RuntimeError):
    """Raised when Windows Firewall rules cannot be inspected reliably."""


def _parse_firewall_block_output(output):
    """Parse the compact JSON emitted by the Windows firewall probe."""
    text = str(output or "").strip()
    if not text:
        return []
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _detect_windows_firewall_blocks(executable=None):
    """Return enabled inbound block rules targeting the supplied executable."""
    if OS_NAME != "Windows":
        return []
    executable = os.path.normcase(os.path.abspath(executable or sys.executable))
    probe = r'''
$exe = [Environment]::GetEnvironmentVariable('D2S_FIREWALL_EXE')
$matches = @(
  Get-NetFirewallRule -Direction Inbound -Action Block -Enabled True -ErrorAction SilentlyContinue |
    ForEach-Object {
      $rule = $_
      $app = $rule | Get-NetFirewallApplicationFilter -ErrorAction SilentlyContinue
      if ($app.Program -and ([IO.Path]::GetFullPath($app.Program) -ieq $exe)) {
        $port = $rule | Get-NetFirewallPortFilter -ErrorAction SilentlyContinue
        [PSCustomObject]@{
          Protocol = [string]$port.Protocol
          LocalPort = [string]$port.LocalPort
          DisplayName = [string]$rule.DisplayName
          Name = [string]$rule.Name
        }
      }
    }
)
if ($matches.Count -eq 0) {
  Write-Output '[]'
} else {
  $matches | ConvertTo-Json -Compress
}
'''
    env = os.environ.copy()
    env["D2S_FIREWALL_EXE"] = executable
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise FirewallProbeError(
            "Windows Firewall detection timed out after 20 seconds."
        ) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise FirewallProbeError(
            f"Windows Firewall detection could not start: {exc}"
        ) from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or f"PowerShell exit code {result.returncode}"
        raise FirewallProbeError(f"Windows Firewall detection failed: {detail}")
    return _parse_firewall_block_output(result.stdout)


def _remove_windows_firewall_blocks(executable=None):
    """Remove only matching inbound block rules; return (success, error)."""
    if OS_NAME != "Windows":
        return True, ""
    executable = os.path.normcase(os.path.abspath(executable or sys.executable))
    command = r'''
$exe = [Environment]::GetEnvironmentVariable('D2S_FIREWALL_EXE')
Get-NetFirewallRule -Direction Inbound -Action Block -Enabled True -ErrorAction SilentlyContinue |
  ForEach-Object {
    $rule = $_
    $app = $rule | Get-NetFirewallApplicationFilter -ErrorAction SilentlyContinue
    if ($app.Program -and ([IO.Path]::GetFullPath($app.Program) -ieq $exe)) {
      Remove-NetFirewallRule -Name $rule.Name -ErrorAction Stop
    }
  }
'''
    env = os.environ.copy()
    env["D2S_FIREWALL_EXE"] = executable
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if result.returncode == 0:
        return True, ""

    # Firewall rule changes normally require elevation. Retry the same narrow
    # rule deletion through one standard Windows UAC prompt.
    encoded = base64.b64encode(command.encode("utf-16le")).decode("ascii")
    elevated = (
        "$p = Start-Process powershell.exe -Verb RunAs -Wait -PassThru "
        f"-ArgumentList @('-NoProfile','-NonInteractive','-EncodedCommand','{encoded}'); "
        "exit $p.ExitCode"
    )
    try:
        elevated_result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", elevated],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if elevated_result.returncode != 0:
        return False, (
            elevated_result.stderr.strip()
            or result.stderr.strip()
            or "Windows UAC authorization was cancelled"
        )
    return True, ""


def _set_alvr_openxr_runtime_override(child_env, run_mode_key):
    """Use ALVR's OpenXR runtime for this child while its server is running."""
    if OS_NAME != "Windows" or run_mode_key != "OpenXR Link":
        return None

    command = (
        "$server = Get-Process -Name 'alvr_openxr_host' "
        "-ErrorAction SilentlyContinue | Select-Object -First 1; "
        "if ($server -and $server.Path) { "
        "$manifest = Join-Path (Split-Path -Parent $server.Path) "
        "'alvr_openxr_runtime.json'; "
        "if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) { "
        "Write-Output ('ALVR_RUNTIME_ERROR:Missing runtime manifest: ' + $manifest) "
        "} else { try { "
        "$runtime = (Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json).runtime; "
        "$dll = $runtime.library_path; "
        "if (-not $dll) { throw 'Manifest has no runtime.library_path' }; "
        "if (-not [IO.Path]::IsPathRooted($dll)) { "
        "$dll = Join-Path (Split-Path -Parent $manifest) $dll }; "
        "if (-not (Test-Path -LiteralPath $dll -PathType Leaf)) { "
        "throw ('Runtime library is missing: ' + $dll) }; "
        "Write-Output $manifest "
        "} catch { Write-Output ('ALVR_RUNTIME_ERROR:' + $_.Exception.Message) } } }"
    )
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None

    manifest_path = next(
        (line.strip() for line in result.stdout.splitlines() if line.strip()),
        None,
    )
    if manifest_path and manifest_path.startswith("ALVR_RUNTIME_ERROR:"):
        raise RuntimeError(manifest_path.removeprefix("ALVR_RUNTIME_ERROR:"))
    if manifest_path:
        child_env["XR_RUNTIME_JSON"] = manifest_path
        child_env["DISABLE_XR_APILAYER_VIRTUALDESKTOP_OCULUS_COMPATIBILITY"] = "1"
    return manifest_path


def _is_asyncio_shutdown_unraisable(unraisable):
    exc = getattr(unraisable, "exc_value", None)
    if str(exc) not in _ASYNCIO_SHUTDOWN_UNRAISABLE_MESSAGES:
        return False
    obj = getattr(unraisable, "object", None)
    module = getattr(obj, "__module__", "")
    qualname = getattr(obj, "__qualname__", "")
    return module in _ASYNCIO_SHUTDOWN_UNRAISABLE_MODULES and qualname.endswith(".__del__")


def _log_item_from_file_line(line: str):
    text = str(line or "").rstrip("\r\n")
    match = _LOG_FILE_LINE_RE.match(text)
    if match:
        level_name = match.group("level")
        levelno = getattr(logging, level_name, logging.INFO)
        return levelno, match.group("name"), match.group("asctime"), text
    legacy_match = _LEGACY_LOG_FILE_LINE_RE.match(text)
    if legacy_match:
        asctime = legacy_match.group("asctime")
        name = legacy_match.group("name")
        message = legacy_match.group("message")
        return logging.INFO, name, asctime, f"[{asctime}] [INFO] [{name}] {message}"
    return None


def _read_log_file_items():
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as file:
            return [item for line in file if (item := _log_item_from_file_line(line)) is not None]
    except OSError:
        return []


def _install_asyncio_shutdown_noise_filter():
    """Suppress known Windows asyncio transport __del__ noise during GUI shutdown."""
    global _asyncio_shutdown_noise_filter_installed
    if _asyncio_shutdown_noise_filter_installed or not hasattr(sys, "unraisablehook"):
        return
    previous_hook = sys.unraisablehook

    def _desktop2stereo_unraisable_hook(unraisable):
        if _is_asyncio_shutdown_unraisable(unraisable):
            return
        previous_hook(unraisable)

    sys.unraisablehook = _desktop2stereo_unraisable_hook
    _asyncio_shutdown_noise_filter_installed = True


def _is_key_console_output(data):
    text = str(data or "").strip()
    if not text:
        return True
    lower = text.lower()
    if any(text.startswith(prefix) for prefix in _NOISY_CONSOLE_PREFIXES):
        return False
    if any(lower.startswith(prefix) for prefix in _DEBUG_CONSOLE_PREFIXES):
        return False
    if lower.startswith("[diag]") and not any(token in lower for token in ("error", "failed", "exception", "exited")):
        return False
    return True


class _FletInfoAsDebugFilter(logging.Filter):
    def filter(self, record):
        if record.levelno == logging.INFO and (
            record.name in _FLET_LOGGER_NAMES
            or record.getMessage().startswith(_FLET_MESSAGE_PREFIXES)
        ):
            record.levelno = logging.DEBUG
            record.levelname = "DEBUG"
        return True


class _HideStructuredProgressFilter(logging.Filter):
    def filter(self, record):
        return _PROGRESS_PREFIX not in record.getMessage()


class _CpuOperationAsCriticalFilter(logging.Filter):
    def filter(self, record):
        message = record.getMessage()
        if "[D2S_METRICS]" in message or "[FPSBreakdown]" in message:
            return True
        text = f"{record.name} {message}".lower()
        if "cpu" in text:
            record.levelno = logging.CRITICAL
            record.levelname = "CRITICAL"
        return True


def _disable_flet_logging():
    for name in _FLET_LOGGER_NAMES:
        logging.getLogger(name).disabled = True


def _setup_file_log_handler():
    """Create (or re-create) the file handler that appends to the log file."""
    global _file_log_handler
    if _file_log_handler is None:
        handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
        handler.setLevel(logging.DEBUG)
        handler.addFilter(_FletInfoAsDebugFilter())
        handler.addFilter(_CpuOperationAsCriticalFilter())
        handler.setFormatter(logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", "%H:%M:%S"
        ))
        logging.getLogger().addHandler(handler)
        _file_log_handler = handler
    return _file_log_handler


def _release_file_log_handler():
    """Close and detach the file handler so the log file is free for the OS.

    The next run re-creates it in append mode; only a GUI restart truncates
    the file. Between runs the GUI logs to console and the GUI queue only.
    """
    global _file_log_handler
    handler = _file_log_handler
    _file_log_handler = None
    if handler is not None:
        try:
            logging.getLogger().removeHandler(handler)
            handler.close()
        except Exception:
            pass


def _truncate_log_file(path: str) -> None:
    """Empty one log file without disturbing a handler that appends to it."""
    try:
        with open(path, "w", encoding="utf-8"):
            pass
    except OSError:
        pass


def reset_run_log() -> None:
    """Start the run log from empty for a new GUI launch.

    The launcher truncates these files only when it can start a new process. A
    second launch of a running GUI is an activation instead, so the running
    window has to drop the old lines itself; otherwise the panel keeps showing
    the previous session and the new launch looks like it never happened.
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    for path in (LOG_FILE, LAUNCHER_STDOUT_LOG, LAUNCHER_STDERR_LOG):
        _truncate_log_file(path)
    logger.info(
        "Desktop2Stereo log restarted %s (new GUI launch)",
        datetime.datetime.now().isoformat(timespec="seconds"),
    )


def _setup_console_logging():
    """Configure console logging, file logging, and GUI log queue."""
    global _console_logging_installed, _gui_log_handler
    _disable_flet_logging()
    if _console_logging_installed:
        _install_asyncio_shutdown_noise_filter()
        return _gui_log_handler

    os.makedirs(LOG_DIR, exist_ok=True)
    _truncate_log_file(LOG_FILE)

    try:
        persistent_paths = {
            os.path.abspath(LOG_FILE),
            os.path.abspath(GUI_ACTIVATION_FILE),
            os.path.abspath(GUI_LOCK_FILE),
            os.path.abspath(GUI_PID_FILE),
            os.path.abspath(RUNTIME_LOCK_FILE),
            os.path.abspath(RUNTIME_PID_FILE),
            os.path.abspath(STREAM_CALIBRATION_PROFILE_FILE),
        }
        for name in os.listdir(LOG_DIR):
            path = os.path.join(LOG_DIR, name)
            if os.path.isfile(path) and os.path.abspath(path) not in persistent_paths:
                try:
                    os.remove(path)
                except Exception:
                    pass
    except Exception:
        pass

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    console_stream = sys.__stderr__ or sys.stderr or open(os.devnull, "w", encoding="utf-8")
    console_handler = logging.StreamHandler(console_stream)
    console_handler.setLevel(logging.DEBUG)
    console_handler.addFilter(_FletInfoAsDebugFilter())
    console_handler.addFilter(_CpuOperationAsCriticalFilter())
    console_handler.addFilter(_NoisyThirdPartyDebugFilter())
    console_handler.addFilter(_HideStructuredProgressFilter())
    console_handler.setFormatter(logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", "%H:%M:%S"
    ))

    _setup_file_log_handler()

    gui_handler = GuiLogHandler(maxlen=2000)
    gui_handler.setLevel(logging.DEBUG)
    gui_handler.addFilter(_FletInfoAsDebugFilter())
    gui_handler.addFilter(_CpuOperationAsCriticalFilter())
    gui_handler.addFilter(_NoisyThirdPartyDebugFilter())
    gui_handler.setFormatter(logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", "%H:%M:%S"
    ))

    root.addHandler(console_handler)
    root.addHandler(gui_handler)
    _gui_log_handler = gui_handler

    class _StreamToLogger:
        def __init__(self, stream_logger, level):
            self.stream_logger = stream_logger
            self.level = level
            self.original = (sys.__stdout__ if level < logging.ERROR else sys.__stderr__) or console_stream
            self._buffer = ""

        def write(self, data):
            if not data:
                return 0
            self._buffer += str(data)
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                self._log(line.rstrip("\r"))
            return len(data)

        def flush(self):
            if self._buffer.strip():
                self._log(self._buffer.strip())
            self._buffer = ""

        def isatty(self):
            try:
                return self.original.isatty()
            except Exception:
                return False

        def fileno(self):
            return self.original.fileno()

        def _log(self, line):
            if line and _is_key_console_output(line):
                self.stream_logger.log(self.level, line)

    _install_asyncio_shutdown_noise_filter()
    sys.stdout = _StreamToLogger(logging.getLogger("stdout"), logging.INFO)
    sys.stderr = _StreamToLogger(logging.getLogger("stderr"), logging.ERROR)
    logger.info("Desktop2Stereo log started %s", datetime.datetime.now().isoformat(timespec="seconds"))
    _console_logging_installed = True
    return gui_handler


def _set_console_quick_edit(enabled: bool):
    """Toggle Windows console Quick Edit mode when a real console is attached."""
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetStdHandle.restype = ctypes.c_void_p
        kernel32.GetStdHandle.argtypes = [ctypes.c_uint32]
        STD_INPUT_HANDLE = -10
        ENABLE_QUICK_EDIT_MODE = 0x0040
        ENABLE_EXTENDED_FLAGS = 0x0080
        h_stdin = kernel32.GetStdHandle(STD_INPUT_HANDLE)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(h_stdin, ctypes.byref(mode)):
            mode.value |= ENABLE_EXTENDED_FLAGS
            if enabled:
                mode.value |= ENABLE_QUICK_EDIT_MODE
            else:
                mode.value &= ~ENABLE_QUICK_EDIT_MODE
            kernel32.SetConsoleMode(h_stdin, mode)
    except Exception:
        pass


# Disable Quick Edit while the worker is running.
_set_console_quick_edit(False)


class GUIProcessMixin:
    """Mixin providing process lifecycle, ESC monitoring, and status for Desktop2StereoGUI."""

    def set_status(self, msg, key=None):
        self._status_message = msg
        self._status_key = key
        self.status_text.value = translate_status(msg, self.locale)
        if msg:
            status_logger.info(self.status_text.value)
        self._safe_update(self.status_text)

    def _refresh_status_display(self):
        message = getattr(self, "_status_message", self.status_text.value)
        self.status_text.value = translate_status(message, self.locale)
        self._safe_update(self.status_text)

    def _set_backend_status(self, payload):
        """Display read-only runtime backend telemetry in the GUI footer."""
        control = getattr(self, "backend_status_text", None)
        if control is None or not isinstance(payload, dict):
            return
        # Store payload for language switch refresh
        self._backend_status_payload = payload
        self._refresh_backend_status_display()

    def _refresh_backend_status_display(self):
        """Refresh the backend status display with current locale."""
        control = getattr(self, "backend_status_text", None)
        payload = getattr(self, "_backend_status_payload", None)
        if control is None:
            return
        # Show placeholder when no payload is available (before runtime starts)
        if payload is None:
            control.value = ""
            self._safe_update(control)
            return
        t = UI_MESSAGES.get(self.locale, UI_MESSAGES["EN"])
        depth = translate_status(payload.get("depth_backend") or "unknown", self.locale)
        stereo = translate_status(payload.get("stereo_backend") or "unknown", self.locale)
        fallback = t.get("Status Yes", "Yes") if payload.get("fallback") else t.get("Status No", "No")
        gpu_to_cpu = t.get("Status Yes", "Yes") if payload.get("gpu_to_cpu") else t.get("Status No", "No")
        zero_copy = t.get("Status Yes", "Yes") if payload.get("zero_copy") else t.get("Status No", "No")
        copies = payload.get("gpu_copy_count", 0)
        resource_kind = translate_status(payload.get("resource_kind") or "unknown", self.locale)
        resource_format = translate_status(payload.get("resource_format") or "unknown", self.locale)
        directml_mode = payload.get("directml_resource_mode")
        reasons = payload.get("fallback_reasons") or []
        reason_text = "; ".join(translate_status(item, self.locale) for item in reasons if item)
        if len(reason_text) > 220:
            reason_text = reason_text[:217] + "..."
        # Get localized labels
        lbl_depth = t.get("Status Depth", "Depth")
        lbl_stereo = t.get("Status Stereo", "Stereo")
        lbl_fallback = t.get("Status Fallback", "Fallback")
        lbl_gpu_to_cpu = t.get("Status CPU Readback", "CPU readback")
        lbl_copies = t.get("Status GPU Copies", "GPU copies")
        lbl_zero_copy = t.get("Status Zero Readback", "Zero readback")
        lbl_resource = t.get("Status Resource", "Resource")
        lbl_directml = t.get("Status DirectML", "DirectML")
        lbl_reason = t.get("Status Reason", "Reason")
        text = (
            f"{lbl_depth}={depth} | {lbl_stereo}={stereo} | {lbl_fallback}={fallback} | "
            f"{lbl_gpu_to_cpu}={gpu_to_cpu} | {lbl_copies}={copies} | {lbl_zero_copy}={zero_copy} | "
            f"{lbl_resource}={resource_kind}/{resource_format}"
        )
        if directml_mode:
            text += f" | {lbl_directml}={directml_mode}"
        if reason_text:
            text += f" | {lbl_reason}={reason_text}"
        control.value = text
        control.visible = True
        bar = getattr(self, "_backend_status_bar", None)
        if bar is not None:
            bar.visible = True
            self._safe_update(control, bar)
        else:
            self._safe_update(control)

    def _set_running_ui(self, running: bool):
        # Keep Stop enabled and avoid updating it across startup/status refreshes.
        # Re-sending its disabled state while the mouse is held cancels Flet's
        # in-progress click gesture, so a long hold would never reach on_click.
        changed_controls = []
        sync_run_button = getattr(self, "_sync_run_button_state", None)
        if callable(sync_run_button):
            run_button_changed = sync_run_button(running=running)
        else:
            run_button_changed = self.run_btn.disabled != running
            self.run_btn.disabled = running
        if run_button_changed:
            changed_controls.append(self.run_btn)
        model_download_btn = getattr(self, "download_model_btn", None)
        if model_download_btn is not None:
            download_disabled = bool(
                running or getattr(self, "_model_download_running", False)
            )
            if model_download_btn.disabled != download_disabled:
                model_download_btn.disabled = download_disabled
                changed_controls.append(model_download_btn)
        if self.stop_btn.disabled:
            self.stop_btn.disabled = False
            changed_controls.append(self.stop_btn)
        stop_text = self._stop_button_text()
        stop_content = getattr(self.stop_btn, "content", None)
        if stop_content is not None and stop_content.value != stop_text:
            stop_content.value = stop_text
            changed_controls.append(self.stop_btn)
        capture_mode_control = getattr(self, "capture_mode_dd", None)
        if capture_mode_control is not None and capture_mode_control.disabled != running:
            capture_mode_control.disabled = running
            changed_controls.append(capture_mode_control)
        calibration_button = getattr(self, "stream_calibration_btn", None)
        if (
            calibration_button is not None
            and calibration_button.disabled != running
        ):
            calibration_button.disabled = running
            changed_controls.append(calibration_button)
        self._set_media_transport_enabled(running=running)
        self._safe_update(*changed_controls)
        self._refresh_openxr_controls_button()

    def _set_media_transport_enabled(self, *, running: bool | None = None) -> None:
        if running is None:
            running = bool(getattr(self, "_starting", False)) or (
                getattr(self, "process", None) is not None
                and getattr(self.process, "returncode", None) is None
            )
        state = getattr(self, "_media_runtime_state", None)
        state = state if isinstance(state, dict) else {}
        ready = bool(state.get("ready", False)) if state else bool(running)
        mode = str(state.get("mode", "")).strip().casefold()
        video = ready and mode not in {"image", "browser"}
        audio = video and bool(state.get("audio_enabled", True))
        active = (
            bool(running)
            and str(getattr(self, "capture_mode_key", "")) in {"File", "Video", "Image"}
            and bool(getattr(self, "_media_session_id", None))
        )
        controls = []
        for name in ("media_rewind_btn", "media_play_btn", "media_forward_btn"):
            control = getattr(self, name, None)
            if control is not None:
                desired = not (active and video)
                if bool(getattr(control, "disabled", False)) != desired:
                    control.disabled = desired
                    controls.append(control)
        seek = getattr(self, "media_seek_slider", None)
        if seek is not None:
            if bool(getattr(seek, "disabled", False)) != (not (active and video)):
                seek.disabled = not (active and video)
                controls.append(seek)
        for name in ("media_mute_btn", "media_volume_slider"):
            control = getattr(self, name, None)
            if control is not None:
                desired = not (active and audio)
                if bool(getattr(control, "disabled", False)) != desired:
                    control.disabled = desired
                    controls.append(control)
        for name in ("media_open_file_btn", "media_open_folder_btn"):
            control = getattr(self, name, None)
            if control is not None:
                desired = not (active and (not state or ready))
                if bool(getattr(control, "disabled", False)) != desired:
                    control.disabled = desired
                    controls.append(control)
        for name in ("media_input_file_btn", "media_input_folder_btn"):
            control = getattr(self, name, None)
            if control is not None:
                desired = bool(running)
                if bool(getattr(control, "disabled", False)) != desired:
                    control.disabled = desired
                    controls.append(control)
        if controls:
            self._safe_update(*controls)

    def _set_openxr_controls_window_state(self, visible: bool) -> None:
        self._openxr_controls_visible = bool(visible)

    def _persist_openxr_floating_widget(self, visible: bool) -> None:
        value = bool(visible)
        self._config["OpenXR Floating Widget"] = value
        path = os.path.join(BASE_DIR, "settings.yaml")
        settings = read_yaml(path)
        if not isinstance(settings, dict):
            settings = {}
        settings["OpenXR Floating Widget"] = value
        ok, error = save_yaml(path, settings)
        if not ok:
            logger.warning("Could not save OpenXR floating widget preference: %s", error)

    def on_openxr_floating_widget_change(self, event=None) -> None:
        control = getattr(event, "control", None) or getattr(
            self, "openxr_floating_widget_cb", None
        )
        if control is None:
            return
        visible = bool(control.value)
        self._persist_openxr_floating_widget(visible)
        if getattr(self, "run_mode_key", "") == "OpenXR Link":
            path = getattr(self, "_openxr_controls_request_path", None)
            if path:
                try:
                    with open(f"{path}.widget", "w", encoding="ascii") as request_file:
                        request_file.write("1" if visible else "0")
                except OSError as exc:
                    logger.warning("Could not change floating widget visibility: %s", exc)

    def _request_openxr_controls_visibility(self, visible: bool) -> bool:
        visible = bool(visible)
        was_visible = bool(getattr(self, "_openxr_controls_visible", False))
        was_pending = bool(getattr(self, "_openxr_controls_pending", False))
        process = getattr(self, "process", None)
        request_path = getattr(self, "_openxr_controls_request_path", None)
        if (
            self.run_mode_key != "OpenXR Link"
            or process is None
            or process.returncode is not None
            or not request_path
        ):
            if not visible:
                self._set_openxr_controls_window_state(False)
            self._refresh_openxr_controls_button()
            return False
        if (
            not visible
            and not was_visible
            and not was_pending
        ):
            return True

        revision = max(
            time.monotonic_ns(),
            int(getattr(self, "_openxr_controls_request_revision", 0)) + 1,
        )
        temporary_path = f"{request_path}.{process.pid}.{revision}.tmp"
        try:
            with open(temporary_path, "w", encoding="utf-8") as request_file:
                request_file.write(f"{process.pid}\n{revision}\n{int(visible)}\n")
            os.replace(temporary_path, request_path)
            self._openxr_controls_request_revision = revision
            self._openxr_controls_pending = visible
            if visible:
                self._set_xr_controls_status("xr_controls_opening")
            else:
                self._set_openxr_controls_window_state(False)
                if was_visible or was_pending:
                    self._set_xr_controls_status("Running")
            return True
        except OSError as exc:
            self._openxr_controls_pending = False
            logger.warning("Could not request OpenXR controls visibility: %s", exc)
            if visible:
                self._set_xr_controls_status("xr_controls_open_failed")
            return False
        finally:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass

    def _refresh_openxr_controls_button(self) -> None:
        control = getattr(self, "openxr_controls_button", None)
        if control is None:
            return
        is_openxr = getattr(self, "run_mode_key", "") == "OpenXR Link"
        widget_checkbox = getattr(self, "openxr_floating_widget_cb", None)
        process = getattr(self, "process", None)
        active = bool(
            is_openxr
            and process is not None
            and getattr(process, "returncode", None) is None
        )
        changed = False
        if control.visible != is_openxr:
            control.visible = is_openxr
            changed = True
        should_disable = not active
        if control.disabled != should_disable:
            control.disabled = should_disable
            changed = True
        if not active:
            self._openxr_controls_visible = False
            self._openxr_controls_pending = False
        if changed:
            self._safe_update(control)
        if widget_checkbox is not None and widget_checkbox.visible != is_openxr:
            widget_checkbox.visible = is_openxr
            self._safe_update(widget_checkbox)

    def open_openxr_controls(self, event=None) -> None:
        process = getattr(self, "process", None)
        if self.run_mode_key != "OpenXR Link" or process is None or process.returncode is not None:
            self._refresh_openxr_controls_button()
            return
        self._request_openxr_controls_visibility(True)

    def _set_xr_controls_status(self, key: str) -> None:
        if getattr(self, "status_text", None) is not None:
            self.set_status(UI_MESSAGES[self.locale][key], key=key)

    def _stop_button_text(self):
        locale = getattr(self, "locale", "EN")
        catalog = UI_MESSAGES.get(locale, UI_MESSAGES["EN"])
        return catalog["Stop"]

    def _refresh_stop_button_label(self):
        stop_btn = getattr(self, "stop_btn", None)
        content = getattr(stop_btn, "content", None)
        if content is None:
            return
        text = self._stop_button_text()
        if content.value != text:
            content.value = text
            self._safe_update(stop_btn)

    def _stream_calibration_auto_enabled(self) -> bool:
        value = str(getattr(self.stream_calibration_mode_dd, "value", "") or "")
        auto_label = str(
            UI_MESSAGES.get(getattr(self, "locale", "EN"), UI_MESSAGES["EN"]).get(
                "Auto Calibration", "Auto Calibration"
            )
        )
        return (
            value.casefold().startswith("auto")
            or value == auto_label
            or value.startswith("自动")
        )

    def _stream_calibration_profile_status(self) -> str:
        """Return current, missing, or stale for the saved calibration profile."""
        if not self._stream_calibration_auto_enabled():
            return "current"
        try:
            with open(STREAM_CALIBRATION_PROFILE_FILE, "r", encoding="utf-8") as file:
                profile = json.load(file)
            if not calibration_fingerprint_matches(profile.get("fingerprint"), self._config):
                return "stale"
            if (
                profile.get("stability", "stable") != "stable"
                and not self._limited_stream_profile_is_usable(profile)
            ):
                return "missing"
            valid = all(
                int(profile.get(key, 0) or 0) > 0
                for key in ("fps", "target_mbps", "peak_mbps")
            )
            return "current" if valid else "missing"
        except (OSError, ValueError, TypeError, AttributeError):
            return "missing"

    def _limited_stream_profile_is_usable(self, profile) -> bool:
        try:
            minimum = int(profile.get("minimum_bitrate_mbps", 0) or 0)
        except (TypeError, ValueError, AttributeError):
            minimum = 0
        if minimum <= 0:
            resolution = profile.get("input_resolution")
            if isinstance(resolution, dict):
                width, height = resolution.get("width"), resolution.get("height")
            elif isinstance(resolution, (tuple, list)) and len(resolution) == 2:
                width, height = resolution
            else:
                width = height = None
            if not width or not height:
                config = getattr(self, "_config", {}) or {}
                identity = config.get("Monitor Identity")
                if isinstance(identity, str):
                    try:
                        identity = json.loads(identity)
                    except ValueError:
                        identity = None
                if not isinstance(identity, dict):
                    identity = (profile.get("fingerprint") or {}).get(
                        "Monitor Identity"
                    )
                    if isinstance(identity, str):
                        try:
                            identity = json.loads(identity)
                        except ValueError:
                            identity = None
                if isinstance(identity, dict):
                    width, height = identity.get("width"), identity.get("height")
            try:
                if not width or not height:
                    return False
                minimum = minimum_bitrate_for_resolution(int(width), int(height))
            except (TypeError, ValueError):
                return False
        return limited_profile_meets_resolution_floor(profile, minimum)

    def _stream_calibration_profile_is_current(self) -> bool:
        return self._stream_calibration_profile_status() == "current"

    def _stream_calibration_failure_is_current(self, profile) -> bool:
        try:
            with open(STREAM_CALIBRATION_STATE_FILE, "r", encoding="utf-8") as file:
                state = json.load(file)
            result = state.get("result") or {}
            created_at = profile.get("created_at")
            return bool(
                created_at is not None
                and state.get("status") == "complete"
                and result.get("stability", "stable") != "stable"
                and result.get("created_at") == created_at
            )
        except (OSError, ValueError, TypeError, AttributeError):
            return False

    def _persist_current_stream_calibration_profile(self) -> None:
        """Restore a completed profile if shutdown raced GUI result handling."""
        if getattr(self, "stream_calibration_mode_dd", None) is None:
            return
        if not self._stream_calibration_auto_enabled():
            return
        try:
            with open(STREAM_CALIBRATION_PROFILE_FILE, "r", encoding="utf-8") as file:
                profile = json.load(file)
            if (
                profile.get("stability", "stable") != "stable"
                and not self._limited_stream_profile_is_usable(profile)
            ):
                return
            if not calibration_fingerprint_matches(profile.get("fingerprint"), self._config):
                return
            fps = int(profile["fps"])
            target = int(profile["target_mbps"])
            peak = int(profile["peak_mbps"])
            crf = recommended_crf_for_bitrate(target)
            if min(fps, target, peak) <= 0:
                return
        except (OSError, ValueError, TypeError, KeyError):
            return

        changed = (
            int(self._config.get("Stream Target FPS", 0) or 0) != fps
            or int(self._config.get("Stream Target Bitrate Mbps", 0) or 0) != target
            or int(self._config.get("Stream Peak Bitrate Mbps", 0) or 0) != peak
            or int(self._config.get("CRF", 0) or 0) != crf
            or not bool(self._config.get("Use Stream Calibration", False))
        )
        if not changed:
            return
        self._config.update({
            "Stream Target FPS": fps,
            "Use Stream Calibration": True,
            "Stream Target Bitrate Mbps": target,
            "Stream Peak Bitrate Mbps": peak,
            "CRF": crf,
        })
        target_control = getattr(self, "target_fps_dd", None)
        if (
            target_control is not None
            and target_fps_setting_key(getattr(self, "run_mode_key", "Local Viewer"))
            == "Stream Target FPS"
        ):
            target_control.value = self._target_fps_to_display(fps)
        crf_control = getattr(self, "crf_tf", None)
        if crf_control is not None:
            crf_control.value = str(crf)
        self._set_stream_bitrate_controls(target, peak)
        ok, error = save_yaml(os.path.join(BASE_DIR, "settings.yaml"), self._config)
        if not ok:
            logger.warning("[StreamCalibration] Failed to restore saved profile: %s", error)

    def _refresh_stream_calibration_status(self) -> None:
        control = getattr(self, "stream_calibration_status", None)
        if control is None:
            return
        # Controls such as the selected monitor resolution tier are derived
        # during GUI startup and are not guaranteed to be present in the
        # YAML loaded before the widgets are applied.  Refresh the effective
        # config before comparing a persisted profile, otherwise a valid
        # profile is incorrectly reported as needing recalibration after a
        # restart.
        collect_config = getattr(self, "_collect_config", None)
        if callable(collect_config):
            collect_config()
        self._persist_current_stream_calibration_profile()
        warning = getattr(self, "stream_calibration_warning", None)
        warning_row = getattr(self, "stream_calibration_warning_row", None)
        result = getattr(self, "stream_calibration_result", None)
        result_row = getattr(self, "stream_calibration_result_row", None)
        recalibrate_hint = getattr(self, "stream_calibration_recalibrate_hint", None)
        recalibrate_hint_row = getattr(self, "stream_calibration_recalibrate_hint_row", None)

        def clear_warning():
            if warning is not None:
                warning.value = ""
                warning.visible = False
            if warning_row is not None:
                warning_row.visible = False

        def clear_result():
            if result is not None:
                result.value = ""
                result.visible = False
            if result_row is not None:
                result_row.visible = False
            if recalibrate_hint is not None:
                recalibrate_hint.value = ""
                recalibrate_hint.visible = False
            if recalibrate_hint_row is not None:
                recalibrate_hint_row.visible = False

        def show_result(
            fps,
            target,
            peak,
            measured=None,
            network_max=None,
            stable=True,
            sufficient=False,
        ):
            network_bitrate = (
                int(round(float(network_max or 0.0)))
                or int(round(float(measured or 0.0)))
                or target
            )
            if result is not None:
                result_key = (
                    "calibration_result_stable"
                    if stable
                    else "calibration_result_sufficient_limited"
                    if sufficient
                    else "calibration_result_limited"
                )
                result.value = UI_MESSAGES[self.locale].get(
                    result_key,
                    "Stable network limit: {network_max} Mbps, safe bitrate: "
                    "{safe_target} Mbps, {fps} FPS.",
                ).format(
                    fps=fps,
                    network_max=network_bitrate,
                    safe_target=target,
                )
                result.color = (
                    ft.Colors.GREEN if stable or sufficient else ft.Colors.ORANGE
                )
                result.visible = True
            if result_row is not None:
                result_row.visible = True
            if recalibrate_hint is not None:
                recalibrate_hint.value = UI_MESSAGES[self.locale].get(
                    "calibration_recalibrate_hint",
                    "Recalibrate after changing the router, Wi-Fi band or headset position; headset/browser/system upgrades; output resolution, codec or quality; or the PC GPU, driver or performance mode.",
                )
                recalibrate_hint.visible = True
            if recalibrate_hint_row is not None:
                recalibrate_hint_row.visible = True

        def show_warning(message):
            if warning is not None:
                warning.value = message
                warning.visible = True
            if warning_row is not None:
                warning_row.visible = True

        def refit_visible_rows():
            fit_window = getattr(self, "_fit_window_to_content", None)
            if callable(fit_window):
                fit_window(update=False, resize_window=True)

        try:
            with open(STREAM_CALIBRATION_PROFILE_FILE, "r", encoding="utf-8") as file:
                profile = json.load(file)
            clear_result()
            is_limited = profile.get("stability", "stable") != "stable"
            limited_usable = (
                is_limited and self._limited_stream_profile_is_usable(profile)
            )
            if is_limited and not limited_usable:
                if not self._stream_calibration_failure_is_current(profile):
                    clear_warning()
                    clear_result()
                    control.value = UI_MESSAGES[self.locale].get(
                        "Not calibrated", "Not calibrated"
                    )
                    control.color = ft.Colors.GREY
                    self._safe_update(control)
                    refit_visible_rows()
                    return
                control.value = UI_MESSAGES[self.locale].get("Not calibrated", "Not calibrated")
                control.color = ft.Colors.ORANGE
                clear_warning()
                show_result(
                    int(profile.get("fps", 0)),
                    int(profile.get("target_mbps", 0)),
                    int(profile.get("peak_mbps", 0)),
                    profile.get("measured_bitrate_mbps"),
                    profile.get("network_max_mbps"),
                    stable=False,
                )
                self._safe_update(control)
                self._safe_update(
                    warning, warning_row, result, result_row,
                    recalibrate_hint, recalibrate_hint_row,
                )
                refit_visible_rows()
                return
            clear_warning()
            show_result(
                int(profile.get("fps", 0)),
                int(profile.get("target_mbps", 0)),
                int(profile.get("peak_mbps", 0)),
                profile.get("measured_bitrate_mbps"),
                profile.get("network_max_mbps"),
                stable=not is_limited,
                sufficient=limited_usable,
            )
            control.value = UI_MESSAGES[self.locale].get(
                "calibration_profile_summary", "{fps} FPS · {target} Mbps"
            ).format(
                fps=int(profile.get("fps", 0)),
                target=int(profile.get("target_mbps", 0)),
            )
            control.color = ft.Colors.ORANGE if is_limited else ft.Colors.GREEN
        except (OSError, ValueError, TypeError):
            saved = getattr(self, "_config", {}) or {}
            saved_fps = int(saved.get("Stream Target FPS", 0) or 0)
            saved_target = int(saved.get("Stream Target Bitrate Mbps", 0) or 0)
            if (
                bool(saved.get("Use Stream Calibration", False))
                and saved_fps > 0
                and saved_target > 0
            ):
                control.value = UI_MESSAGES[self.locale].get(
                    "calibration_profile_summary", "{fps} FPS · {target} Mbps"
                ).format(fps=saved_fps, target=saved_target)
                control.color = ft.Colors.GREEN
                clear_warning()
                show_result(
                    saved_fps,
                    saved_target,
                    int(saved.get("Stream Peak Bitrate Mbps", 0) or 0),
                    stable=True,
                )
                self._safe_update(control)
                self._safe_update(
                    result, result_row,
                    recalibrate_hint, recalibrate_hint_row,
                )
                refit_visible_rows()
                return
            clear_warning()
            clear_result()
            control.value = UI_MESSAGES[self.locale].get(
                "Not calibrated", "Not calibrated"
            )
            control.color = ft.Colors.GREY
        self._safe_update(control)
        self._safe_update(
            warning, warning_row, result, result_row,
            recalibrate_hint, recalibrate_hint_row,
        )
        refit_visible_rows()

    def start_stream_calibration(self, _event=None) -> None:
        if self._starting or (self.process and self.process.returncode is None):
            self.set_status(UI_MESSAGES[self.locale]["A thread already running!"])
            return
        if not supports_network_calibration(self.run_mode_key, self.stream_proto_dd.value):
            self.set_status(UI_MESSAGES[self.locale].get(
                "calibration_requires_advanced",
                "Automatic calibration requires Advanced Streaming with WebRTC.",
            ))
            return
        if int(self.stream_port_tf.value or DEFAULT_PORT) >= 65535:
            self.set_status(UI_MESSAGES[self.locale].get(
                "calibration_port_unavailable",
                "Automatic calibration needs the port immediately after the WebRTC port.",
            ))
            return
        ok, error = self._validate_config_before_run()
        if not ok:
            self.set_status(error)
            return
        try:
            os.remove(STREAM_CALIBRATION_STATE_FILE)
        except FileNotFoundError:
            pass
        self._refresh_stream_calibration_status()
        self._calibration_previous_target_value = self.target_fps_dd.value
        self.target_fps_dd.value = self._target_fps_to_display(0)
        self._calibration_active = True
        self._calibration_run_requested = True
        self._show_stream_calibration_dialog()
        self.save_and_run(None)
        previous = getattr(self, "_calibration_poll_task", None)
        if previous is not None and not previous.done():
            previous.cancel()
        self._calibration_poll_task = asyncio.create_task(
            self._poll_stream_calibration()
        )

    def _show_stream_calibration_dialog(self) -> None:
        port = min(65535, int(self.stream_port_tf.value or DEFAULT_PORT) + 1)
        local_ip = getattr(self, "_local_ip_cache", "127.0.0.1")
        self._calibration_dialog_url = ft.Text(
            f"http://{local_ip}:{port}/", selectable=True, color=ft.Colors.BLUE
        )
        self._calibration_dialog_stage = ft.Text(UI_MESSAGES[self.locale].get(
            "calibration_waiting", "Waiting for the headset to open the test page..."
        ))
        self._calibration_dialog_detail = ft.Text("", selectable=True)
        self._calibration_dialog_progress = ft.ProgressBar(value=0.0)
        self._calibration_dialog_firewall_hint = ft.Text(
            UI_MESSAGES[self.locale].get(
                "calibration_firewall_manual_hint",
                "If the headset does not respond when opening port {port}, click Detect Firewall Rules.",
            ).format(port=port),
            color=ft.Colors.ORANGE,
        )
        self._calibration_firewall_btn = ft.Button(
            content=ft.Text(UI_MESSAGES[self.locale].get(
                "Detect Firewall Rules", "Detect Firewall Rules"
            )),
            on_click=self.check_stream_calibration_firewall,
        )
        self._calibration_dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text(UI_MESSAGES[self.locale].get(
                "Automatic Network and Performance Calibration",
                "Automatic Network and Performance Calibration",
            )),
            content=ft.Column(
                [
                    ft.Text(UI_MESSAGES[self.locale].get(
                        "calibration_open_headset_url",
                        "Open this address in the headset browser and keep the page visible:",
                    )),
                    self._calibration_dialog_url,
                    self._calibration_dialog_stage,
                    self._calibration_dialog_progress,
                    self._calibration_dialog_detail,
                    self._calibration_dialog_firewall_hint,
                ],
                width=520,
                height=250,
                spacing=12,
            ),
            actions=[
                self._calibration_firewall_btn,
                ft.Button(
                    content=ft.Text(UI_MESSAGES[self.locale].get(
                        "Cancel Calibration", "Cancel Calibration"
                    )),
                    on_click=self._cancel_stream_calibration,
                ),
            ],
        )
        self.page.show_dialog(self._calibration_dialog)

    def check_stream_calibration_firewall(self, _event=None) -> None:
        task = getattr(self, "_calibration_firewall_task", None)
        if task is not None and not task.done():
            return
        self._calibration_firewall_task = asyncio.create_task(
            self._check_stream_calibration_firewall_async()
        )

    async def _check_stream_calibration_firewall_async(self) -> None:
        button = getattr(self, "_calibration_firewall_btn", None)
        hint = getattr(self, "_calibration_dialog_firewall_hint", None)
        checking = UI_MESSAGES[self.locale].get(
            "calibration_firewall_checking",
            "Checking Windows Firewall rules...",
        )
        if button is not None:
            button.disabled = True
        if hint is not None:
            hint.value = checking
        self.set_status(checking)
        self._safe_update(button, hint)
        try:
            firewall_blocks = await asyncio.to_thread(
                _detect_windows_firewall_blocks
            )
            if not firewall_blocks:
                message = UI_MESSAGES[self.locale].get(
                    "calibration_firewall_no_blocks",
                    "No inbound block rules were found for the bundled Python.",
                )
            else:
                protocols = sorted({
                    str(item.get("Protocol", "")).upper()
                    for item in firewall_blocks
                    if item.get("Protocol")
                })
                rule_names = sorted({
                    str(item.get("DisplayName", "")).strip()
                    for item in firewall_blocks
                    if item.get("DisplayName")
                })
                protocol_text = "/".join(protocols) or "TCP/UDP"
                logger.warning(
                    "[StreamCalibration] Windows Firewall inbound block detected: protocols=%s rules=%s",
                    protocol_text,
                    ", ".join(rule_names) or "(unnamed)",
                )
                removed, remove_error = await asyncio.to_thread(
                    _remove_windows_firewall_blocks
                )
                if not removed:
                    message = UI_MESSAGES[self.locale].get(
                        "calibration_firewall_remove_failed",
                        "Windows Firewall is blocking the bundled Python inbound connection ({protocol}), and the rule could not be removed. Run Desktop2Stereo as administrator and try again.",
                    ).format(protocol=protocol_text)
                    logger.error(
                        "[StreamCalibration] Failed to remove Windows Firewall block: %s",
                        remove_error,
                    )
                else:
                    message = UI_MESSAGES[self.locale].get(
                        "calibration_firewall_removed",
                        "Matching Windows Firewall block rules were removed. Open the headset page again.",
                    )
                    logger.info(
                        "[StreamCalibration] Removed Windows Firewall inbound block rules for %s",
                        sys.executable,
                    )
        except FirewallProbeError as exc:
            message = UI_MESSAGES[self.locale].get(
                "calibration_firewall_probe_failed",
                "Windows Firewall detection failed: {error}",
            ).format(error=exc)
            logger.error("[StreamCalibration] %s", message)
        finally:
            if button is not None:
                button.disabled = False
        if hint is not None:
            hint.value = message
        self.set_status(message)
        self._safe_update(button, hint)

    def _cancel_stream_calibration(self, _event=None) -> None:
        self._calibration_run_requested = False
        self._restore_precalibration_target()
        self.stop_process()
        self._close_stream_calibration_dialog()

    def _close_stream_calibration_dialog(self, _event=None) -> None:
        if self._calibration_dialog is not None:
            try:
                self.page.pop_dialog()
            except Exception:
                pass
            self._calibration_dialog = None

    def _restore_precalibration_target(self) -> None:
        previous = self._calibration_previous_target_value
        self._calibration_previous_target_value = None
        self._calibration_active = False
        if previous is None:
            return
        self.target_fps_dd.value = previous
        self._collect_config()
        save_yaml(os.path.join(BASE_DIR, "settings.yaml"), self._config)

    async def _poll_stream_calibration(self) -> None:
        try:
            while not getattr(self, "_closed", False):
                await asyncio.sleep(0.5)
                try:
                    with open(STREAM_CALIBRATION_STATE_FILE, "r", encoding="utf-8") as file:
                        state = json.load(file)
                except (OSError, ValueError):
                    if self.process is None and not self._starting:
                        return
                    continue
                status = str(state.get("status", "waiting_receiver"))
                tier = state.get("tier") or {}
                overall = float(state.get("overall_progress", 0.0) or 0.0)
                if getattr(self, "_calibration_dialog_progress", None) is not None:
                    self._calibration_dialog_progress.value = min(1.0, overall)
                    stage_key = {
                        "waiting_receiver": "calibration_waiting",
                        "settling": "calibration_settling",
                        "testing": "calibration_testing",
                        "reconnecting": "calibration_reconnecting",
                        "complete": "calibration_complete",
                    }.get(status, "calibration_waiting")
                    self._calibration_dialog_stage.value = UI_MESSAGES[self.locale].get(
                        stage_key, status
                    ).format(fps=int(tier.get("fps", 0) or 0))
                    sender = state.get("sender") or {}
                    sender_detail = UI_MESSAGES[self.locale]["calibration_sender_metrics"].format(
                        fps=int(tier.get("fps", 0) or 0),
                        bitrate=int(tier.get("target_mbps", 0) or 0),
                        submitted=f"{float(sender.get('submitted_fps', 0.0) or 0.0):.1f}",
                        samples=int(state.get("receiver_samples", 0) or 0),
                    )
                    receiver = state.get("receiver_latest") or {}
                    receiver_detail = UI_MESSAGES[self.locale].get(
                        "calibration_receiver_metrics",
                        "decode {decoded} FPS · bitrate {bitrate} Mbps · dropped {dropped} · freeze {freeze} · lost {lost} · jitter {jitter} ms",
                    ).format(
                        decoded=float(receiver.get("decoded_fps", 0.0) or 0.0),
                        bitrate=float(receiver.get("bitrate_mbps", 0.0) or 0.0),
                        dropped=int(receiver.get("dropped_frames", 0) or 0),
                        freeze=int(receiver.get("freeze_count", 0) or 0),
                        lost=int(receiver.get("packets_lost", 0) or 0),
                        jitter=float(receiver.get("jitter_buffer_ms", 0.0) or 0.0),
                    )
                    self._calibration_dialog_detail.value = f"{sender_detail}\n{receiver_detail}"
                    self._safe_update(
                        self._calibration_dialog_progress,
                        self._calibration_dialog_stage,
                        self._calibration_dialog_detail,
                    )
                if status == "complete":
                    await self._apply_stream_calibration_profile()
                    return
        except asyncio.CancelledError:
            return

    async def _apply_stream_calibration_profile(self) -> None:
        try:
            with open(STREAM_CALIBRATION_PROFILE_FILE, "r", encoding="utf-8") as file:
                profile = json.load(file)
            fps = int(profile["fps"])
            target = int(profile["target_mbps"])
            peak = int(profile["peak_mbps"])
            crf = recommended_crf_for_bitrate(target)
            network_max = int(
                profile.get("network_max_mbps", 0)
                or round(float(profile.get("measured_bitrate_mbps", 0.0) or 0.0))
                or target
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.set_status(f"Calibration result error: {exc}")
            return
        limited_usable = (
            profile.get("stability", "stable") != "stable"
            and self._limited_stream_profile_is_usable(profile)
        )
        if (
            profile.get("stability", "stable") != "stable"
            and not limited_usable
        ):
            await self._async_stop()
            self._restore_precalibration_target()
            message = UI_MESSAGES[self.locale].get(
                "calibration_bandwidth_insufficient",
                "Bandwidth is insufficient for the current resolution; lower the resolution and recalibrate.",
            )
            self._refresh_stream_calibration_status()
            self.set_status(message)
            if self._calibration_dialog is not None:
                self._calibration_dialog.actions = [ft.Button(
                    content=ft.Text(UI_MESSAGES[self.locale].get("Close", "Close")),
                    on_click=self._close_stream_calibration_dialog,
                )]
                self._calibration_dialog_progress.value = 1.0
                self._calibration_dialog_detail.value = message
                self._safe_update(self._calibration_dialog)
            return
        # Calibration is a temporary run. Stop MediaMTX/FFmpeg/the calibration
        # HTTP server before applying and presenting the final profile.
        await self._async_stop()
        self.target_fps_dd.value = str(fps)
        self._calibration_previous_target_value = None
        self._calibration_active = False
        self.stream_calibration_mode_dd.value = UI_MESSAGES[self.locale].get(
            "Auto Calibration", "Auto Calibration"
        )
        self._config["Stream Target FPS"] = fps
        self._config["Use Stream Calibration"] = True
        self._config["Stream Target Bitrate Mbps"] = target
        self._config["Stream Peak Bitrate Mbps"] = peak
        self._config["CRF"] = crf
        crf_control = getattr(self, "crf_tf", None)
        if crf_control is not None:
            crf_control.value = str(crf)
        self._set_stream_bitrate_controls(target, peak)
        self._collect_config()
        ok, error = save_yaml(os.path.join(BASE_DIR, "settings.yaml"), self._config)
        if not ok:
            self.set_status(UI_MESSAGES[self.locale]["failed_save_yaml"].format(error))
            return
        self._refresh_stream_calibration_status()
        self.set_status(UI_MESSAGES[self.locale].get(
            "calibration_applied", "Calibration applied: {fps} FPS, {target} Mbps"
        ).format(fps=fps, target=target))
        if self._calibration_dialog is not None:
            self._calibration_dialog.actions = [ft.Button(
                content=ft.Text(UI_MESSAGES[self.locale].get("Close", "Close")),
                on_click=self._close_stream_calibration_dialog,
            )]
            self._calibration_dialog_progress.value = 1.0
            result_key = (
                "calibration_result_sufficient_limited"
                if limited_usable
                else "calibration_result"
            )
            self._calibration_dialog_detail.value = UI_MESSAGES[self.locale].get(
                result_key,
                "Stable network limit: {network_max} Mbps · safe bitrate: "
                "{target} Mbps · peak {peak} Mbps · {fps} FPS",
            ).format(
                fps=fps,
                target=target,
                safe_target=target,
                peak=peak,
                network_max=network_max,
            )
            self._safe_update(self._calibration_dialog)

    def _diag(self, msg, error=False):
        os.makedirs(LOG_DIR, exist_ok=True)
        level_name = "ERROR" if error else "INFO"
        timestamp = datetime.datetime.now().strftime('%H:%M:%S')
        lines = str(msg).splitlines() or [""]
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                for line in lines:
                    f.write(f"[{timestamp}] [{level_name}] [diag] {line}\n")
        except Exception:
            pass
        if error:
            try:
                original = getattr(sys.stdout, "original", sys.stdout)
                for line in lines:
                    original.write(f"[{timestamp}] [{level_name}] [diag] {line}\n")
                original.flush()
            except Exception:
                pass

    # ── save & run ──

    def _validate_config_before_run(self):
        gpu_check = getattr(self, "_gpu_inference_allowed", None)
        if callable(gpu_check) and not gpu_check():
            return False, UI_MESSAGES[self.locale].get(
                "GPU-only depth inference requires a GPU compute device",
                "GPU-only depth inference requires a GPU compute device",
            )
        monitor_count = self._get_monitor_count()
        input_monitor_index = self.monitor_label_to_index.get(self.monitor_dd.value)
        output_monitor_index = self.monitor_label_to_index.get(
            self.stereo_monitor_dd.value
        )
        same_monitor_local_3d = is_local_same_monitor_3d_mode(
            self.run_mode_key,
            os_name=OS_NAME,
            monitor_count=monitor_count,
            capture_mode=self.capture_mode_key,
            input_monitor_index=input_monitor_index,
            output_monitor_index=output_monitor_index,
        )
        file_mode = self.capture_mode_key == "File"
        if file_mode:
            source_ready, source_error = self._media_source_readiness()
            if not source_ready:
                return False, source_error
        # Local Viewer supports same-monitor SBS on Windows and macOS. The
        # runtime excludes its output window from the monitor-capture session
        # while keeping it visible to OBS and other capture clients. Do not
        # block this mode when only one display exists.
        if self.capture_mode_key == "Monitor" and (
            getattr(self, "_missing_monitor_identity", False)
            or not self.monitor_dd.value
        ):
            return False, UI_MESSAGES[self.locale]["Selected input display is unavailable"]
        if (
            self.run_mode_key == "Local Viewer"
            and not same_monitor_local_3d
            and not (file_mode and monitor_count <= 1)
            and (
                getattr(self, "_missing_stereo_output_identity", False)
                or not self.stereo_monitor_dd.value
            )
        ):
            return False, UI_MESSAGES[self.locale][
                "Selected stereo output display is unavailable"
            ]
        try:
            port_val = int(self.stream_port_tf.value) if self.stream_port_tf.value else DEFAULT_PORT
            if not (1 <= port_val <= 65535):
                return False, UI_MESSAGES[self.locale]["Invalid port number (1-65535)"]
        except ValueError:
            return False, UI_MESSAGES[self.locale]["Invalid port number (1-65535)"]
        try:
            crf_val = int(self.crf_tf.value) if self.crf_tf.value else DEFAULTS["CRF"]
            if not (0 <= crf_val <= 51):
                return False, UI_MESSAGES[self.locale]["err_crf"]
        except ValueError:
            return False, UI_MESSAGES[self.locale]["err_crf"]
        if self.run_mode_key == "RTMP Streamer" and not self._stream_calibration_auto_enabled():
            try:
                target_bitrate = int(
                    round(float(self.stream_target_bitrate_slider.value))
                )
            except (TypeError, ValueError):
                return False, UI_MESSAGES[self.locale]["err_stream_bitrate"]
            if not 5 <= target_bitrate <= 35:
                return False, UI_MESSAGES[self.locale]["err_stream_bitrate"]
        try:
            delay_val = float(self.audio_delay_tf.value) if self.audio_delay_tf.value else DEFAULTS["Audio Delay"]
            if not (-10 <= delay_val <= 10):
                return False, UI_MESSAGES[self.locale]["err_audio_delay"]
        except ValueError:
            return False, UI_MESSAGES[self.locale]["err_audio_delay"]
        sk = self.stream_key_tf.value or "live"
        if not re.match(r'^[A-Za-z0-9_-]+$', sk) or len(sk) > 64:
            return False, UI_MESSAGES[self.locale]["err_stream_key"]
        if self.capture_mode_key == "Window":
            if not self.selected_window_name:
                return False, UI_MESSAGES[self.locale]["Please select a window before running in Window capture mode"]
            windows = list_windows()
            exists = any(
                (w.get("handle") is not None and w["handle"] == self.selected_window_handle)
                or (w.get("handle") is None and w["title"] == self.selected_window_name)
                for w in windows)
            if not exists:
                return False, UI_MESSAGES[self.locale]["The selected window no longer exists. Please refresh and select a valid window."]
        return True, ""

    def save_and_run(self, e):
        if getattr(self, "_model_download_running", False):
            self.set_status(UI_MESSAGES[self.locale]["A model download is already in progress"])
            self.page.update()
            return
        if self._starting or (self.process and self.process.returncode is None):
            self.set_status(UI_MESSAGES[self.locale]["A thread already running!"])
            self.page.update()
            return
        if (
            supports_network_calibration(self.run_mode_key, self.stream_proto_dd.value)
            and self._stream_calibration_auto_enabled()
            and not self._calibration_run_requested
        ):
            # Collect the current controls before comparing the fingerprint;
            # unsaved GUI changes must invalidate the previous profile too.
            self._collect_config()
            profile_status = self._stream_calibration_profile_status()
            if profile_status != "current":
                logger.info(
                    "[StreamCalibration] Automatic calibration required before run: profile %s",
                    profile_status,
                )
                self.start_stream_calibration()
                return
        ok, err = self._validate_config_before_run()
        if not ok:
            self.set_status(err)
            return
        self._starting = True
        self._cancel_starting = False
        self._esc_stopped = False
        self._stopping = False
        self._user_stop_requested = False
        # A manual Start resets the OpenXR fatal auto-relaunch budget.
        self._auto_relaunch_count = 0
        # Re-attach the file handler (append mode) for this run's log output;
        # it was released after the previous run so the file stayed free.
        _setup_file_log_handler()
        _set_console_quick_edit(False)
        self._set_log_panel_visible(self._config.get("Show Log Panel", DEFAULTS["Show Log Panel"]))
        self._set_running_ui(True)
        self._collect_config()
        if (
            self.run_mode_key == "RTMP Streamer"
            and self._config.get("Display Mode") == "Full-SBS"
        ):
            status_logger.warning(
                UI_MESSAGES[self.locale]["full_sbs_stream_advisory"]
            )
        ok, err = save_yaml(os.path.join(BASE_DIR, "settings.yaml"), self._config)
        if not ok:
            self.set_status(UI_MESSAGES[self.locale]["failed_save_yaml"].format(err))
            self._starting = False
            self._set_running_ui(False)
            return
        self.set_status(UI_MESSAGES[self.locale]["Countdown"], key="Countdown")
        self.page.update()
        asyncio.create_task(self._countdown_and_run(0.5))

    def _configure_media_runtime(self, child_env):
        inherited_media_env = {
            key: child_env.get(key)
            for key in (
                "D2S_MEDIA_PATH",
                "D2S_MEDIA_CONTROL_PATH",
                "D2S_MEDIA_STATE_PATH",
                "D2S_MEDIA_HISTORY_PATH",
                "D2S_MEDIA_SESSION_ID",
                "D2S_MEDIA_RESUME_POSITION",
                "D2S_MEDIA_VOLUME",
                "D2S_MEDIA_MUTED",
                "D2S_MEDIA_BROWSER_DIRECTORY",
            )
        }
        for key in inherited_media_env:
            child_env.pop(key, None)
        child_env.pop("D2S_WINDOW_HANDLE", None)
        if str(getattr(self, "capture_mode_key", "")) == "Window":
            handle = getattr(self, "selected_window_handle", None)
            if handle:
                child_env["D2S_WINDOW_HANDLE"] = str(int(handle))

        self._media_session_id = None
        self._media_control_path = None
        self._media_state_path = None
        self._media_path = ""
        self._media_resume_position = 0.0
        self._media_runtime_state = None

        capture_mode = str(
            getattr(self, "capture_mode_key", "") or ""
        ).strip().casefold()
        if capture_mode not in {"file", "video", "image"}:
            return

        config = getattr(self, "_config", {})
        if not isinstance(config, dict):
            config = {}
        media_path = str(
            config.get("Media Path")
            or inherited_media_env.get("D2S_MEDIA_PATH")
            or ""
        ).strip()
        resume_value = config.get("Media Playback Position")
        if resume_value in (None, ""):
            resume_value = inherited_media_env.get(
                "D2S_MEDIA_RESUME_POSITION", "0"
            )
        try:
            resume_position = float(resume_value or 0.0)
        except (TypeError, ValueError):
            resume_position = 0.0
        if not math.isfinite(resume_position):
            resume_position = 0.0
        resume_position = max(0.0, resume_position)
        if capture_mode == "image":
            resume_position = 0.0

        os.makedirs(LOG_DIR, exist_ok=True)
        session_id = f"{os.getpid()}-{time.time_ns()}-{uuid.uuid4().hex}"
        control_path = os.path.abspath(
            os.path.join(LOG_DIR, f"media-{session_id}.control.json")
        )
        state_path = os.path.abspath(
            os.path.join(LOG_DIR, f"media-{session_id}.state.json")
        )
        history_path = os.path.abspath(
            os.path.join(LOG_DIR, "media-recent.json")
        )
        browser_directory = str(
            config.get("Media Browser Directory")
            or (os.path.dirname(media_path) if media_path else "")
            or ""
        )
        child_env.update({
            "D2S_MEDIA_PATH": media_path,
            "D2S_MEDIA_CONTROL_PATH": control_path,
            "D2S_MEDIA_STATE_PATH": state_path,
            "D2S_MEDIA_HISTORY_PATH": history_path,
            "D2S_MEDIA_SESSION_ID": session_id,
            "D2S_MEDIA_RESUME_POSITION": str(resume_position),
            "D2S_MEDIA_VOLUME": str(config.get("Media Volume", 1.0)),
            "D2S_MEDIA_MUTED": "1" if config.get("Media Muted", False) else "0",
            "D2S_MEDIA_BROWSER_DIRECTORY": browser_directory,
        })
        self._media_session_id = session_id
        self._media_control_path = control_path
        self._media_state_path = state_path
        self._media_path = media_path
        self._media_resume_position = resume_position
        self.media_path = media_path
        self.media_resume_position = resume_position
        if isinstance(getattr(self, "_config", None), dict):
            if media_path:
                self._config["Media Path"] = media_path
            self._config["Media Playback Position"] = resume_position

    async def _countdown_and_run(self, seconds):
        self._diag("_countdown_and_run scheduled")
        try:
            if self.process and self.process.returncode is None:
                self.set_status(UI_MESSAGES[self.locale]["A thread already running!"])
                self._diag("already running, return")
                return
            if seconds > 0:
                await asyncio.sleep(seconds)
            if self._cancel_starting:
                self._cancel_starting = False
                self._diag("cancelled, return")
                return
            status_logger.info(UI_MESSAGES[self.locale].get("Starting Desktop2Stereo...", "Starting Desktop2Stereo...").format(self.run_mode_key))
            shutdown_event.clear()
            try:
                if os.path.exists(STOP_REQUEST_FILE):
                    os.remove(STOP_REQUEST_FILE)
            except Exception:
                pass
            child_args = [
                sys.executable,
                "-u",
                "-X",
                "faulthandler",
                os.path.join(BASE_DIR, "main.py"),
                "--runtime",
            ]
            child_env = os.environ.copy()
            child_env["DESKTOP2STEREO_LOCALE"] = self.locale
            child_env["PYTHONIOENCODING"] = "utf-8"
            _configure_settings_read_path(child_env)
            self._configure_media_runtime(child_env)
            runtime_override = _set_alvr_openxr_runtime_override(
                child_env, self.run_mode_key
            )
            if runtime_override:
                self._diag(
                    f"Using ALVR OpenXR runtime for D2S child: {runtime_override}"
                )
            if OS_NAME == "Darwin":
                from utils.vulkan_env import apply_macos_vulkan_env

                apply_macos_vulkan_env(child_env)
            child_env["D2S_STOP_REQUEST_FILE"] = STOP_REQUEST_FILE
            self._openxr_controls_request_path = None
            self._openxr_controls_visible = False
            self._openxr_controls_pending = False
            self._openxr_controls_request_revision = 0
            self._moonlight_pairing_request_path = None
            calibration_requested = self._calibration_run_requested
            self._calibration_run_requested = False
            if calibration_requested:
                child_env["D2S_STREAM_CALIBRATE"] = "1"
            if self.run_mode_key == "OpenXR Link":
                request_token = f"{os.getpid()}-{time.time_ns()}"
                request_path = os.path.join(
                    LOG_DIR, f"openxr-controls-{request_token}.request"
                )
                self._openxr_controls_request_path = request_path
                child_env["D2S_OPENXR_CONTROLS_REQUEST_FILE"] = request_path
                child_env["D2S_OPENXR_FLOATING_WIDGET"] = str(int(bool(
                    getattr(getattr(self, "openxr_floating_widget_cb", None), "value", True)
                )))
                child_env.setdefault("D2S_FPS_BREAKDOWN", "1")
                child_env.setdefault("D2S_OPENXR_DEBUG", "1")
                child_env.setdefault("D2S_OPENXR_ASYNC_EFFECTS", "0")
            elif self.run_mode_key == "Moonlight Streamer" and OS_NAME in ("Windows", "Darwin"):
                from streaming.moonlight_paths import moonlight_state_directory

                state_dir = moonlight_state_directory()
                os.makedirs(state_dir, exist_ok=True)
                request_token = f"{os.getpid()}-{time.time_ns()}"
                request_path = os.path.join(
                    state_dir, f"pairing-request-{request_token}.json"
                )
                self._moonlight_pairing_request_path = request_path
                child_env["D2S_MOONLIGHT_PAIRING_REQUEST_FILE"] = request_path
            if OS_NAME == "Windows":
                self.process = await asyncio.create_subprocess_exec(
                    *child_args,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                    env=child_env,
                )
            else:
                self.process = await asyncio.create_subprocess_exec(
                    *child_args,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                    env=child_env,
                )
            self._refresh_openxr_controls_button()
            self._sync_moonlight_button_state()
            self._diag(f"process started, pid={self.process.pid}, log={LOG_FILE}")
            asyncio.create_task(self._pump_child_output(self.process))
            if self.run_mode_key == "Moonlight Streamer" and OS_NAME in ("Windows", "Darwin"):
                asyncio.create_task(
                    self._watch_moonlight_pairing_requests(self.process)
                )
            self.set_status(UI_MESSAGES[self.locale]["Running"], key="Running")
            self.page.update()
            asyncio.create_task(self._monitor_process_task())
            self._diag("monitor_task created")
            for _ in range(8):
                await asyncio.sleep(1)
                if self.process and self.process.returncode is not None:
                    self._diag(f"process exited during wait, code={self.process.returncode}")
                    break
            _save_run_completion_flags(os.path.join(BASE_DIR, "settings.yaml"))
        except Exception as e:
            self._diag(f"_countdown_and_run failed:\n{traceback.format_exc()}", error=True)
            if self._calibration_active:
                self._restore_precalibration_target()
                self._close_stream_calibration_dialog()
            self.set_status(UI_MESSAGES[self.locale]["err_start_failed"].format(e))
            self.page.update()
        finally:
            self._starting = False

    async def _pump_child_output(self, proc):
        try:
            stream = proc.stdout
            if stream is None:
                return
            pending = ""
            while True:
                raw = await stream.read(4096)
                if not raw:
                    break
                try:
                    pending += raw.decode("utf-8", errors="replace")
                except Exception:
                    pending += repr(raw)
                lines = pending.splitlines(keepends=True)
                if lines and not lines[-1].endswith(("\n", "\r")):
                    pending = lines[-1]
                    lines = lines[:-1]
                else:
                    pending = ""
                for line in lines:
                    if "[D2S_OPENXR_CONTROLS]" in line and self.process is not proc:
                        continue
                    self._log_child_line(line.rstrip("\r\n"))
            if pending.strip() and (
                self.process is proc or "[D2S_OPENXR_CONTROLS]" not in pending
            ):
                self._log_child_line(pending.strip())
        except Exception as e:
            logger.exception("_pump_child_output exception: %s", e)
            self._diag(f"_pump_child_output exception: {e}\n{traceback.format_exc()}", error=True)

    def _poll_media_state(self):
        state_path = getattr(self, "_media_state_path", None)
        session_id = getattr(self, "_media_session_id", None)
        if not state_path or not session_id:
            return False
        try:
            with open(state_path, "r", encoding="utf-8") as stream:
                state = json.load(stream)
        except (OSError, ValueError):
            return False
        if not isinstance(state, dict) or state.get("session") != session_id:
            return False

        media_path = str(state.get("path") or self._media_path or "").strip()
        position = self._media_resume_position
        try:
            candidate_position = float(state.get("position", position))
            if math.isfinite(candidate_position) and candidate_position >= 0.0:
                position = candidate_position
        except (TypeError, ValueError):
            pass
        duration = 0.0
        try:
            candidate_duration = float(state.get("duration", 0.0))
            if math.isfinite(candidate_duration) and candidate_duration >= 0.0:
                duration = candidate_duration
        except (TypeError, ValueError):
            pass

        state = dict(state)
        state["path"] = media_path
        state["position"] = position
        state["duration"] = duration
        state["playing"] = bool(state.get("playing", False))
        state["status"] = str(
            state.get("error")
            or (
                "Playing"
                if state["playing"]
                else "Ready"
                if str(state.get("mode", "")).casefold() in {"image", "browser"}
                else "Paused"
            )
        )
        state["decode_error"] = str(
            state.get("error") or state.get("decode_fallback_reason") or ""
        )
        state["audio_error"] = str(state.get("audio_error") or "")
        self._media_runtime_state = state
        self._media_path = media_path
        self._media_resume_position = position
        self.media_path = media_path
        self.media_resume_position = position
        config = getattr(self, "_config", None)
        if isinstance(config, dict):
            if media_path:
                config["Media Path"] = media_path
            config["Media Playback Position"] = position
            if state.get("volume") is not None:
                config["Media Volume"] = state.get("volume")
            config["Media Muted"] = bool(state.get("muted", False))
            if state.get("browser_path"):
                config["Media Browser Directory"] = state.get("browser_path")

        messages = UI_MESSAGES.get(
            getattr(self, "locale", "EN"), UI_MESSAGES["EN"]
        )
        error_messages = []
        if state.get("error"):
            error_messages.append(
                f"{messages.get('Media error', 'Media error')}: {state['error']}"
            )
        if state.get("decode_fallback_reason"):
            error_messages.append(f"Decode: {state['decode_fallback_reason']}")
        if state["audio_error"]:
            error_messages.append(f"Audio: {state['audio_error']}")
        status_text = " | ".join(error_messages) or messages.get(
            state["status"], state["status"]
        )

        def format_time(value):
            total_seconds = max(0, int(value))
            hours, remainder = divmod(total_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            if hours:
                return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            return f"{minutes:02d}:{seconds:02d}"

        changed_controls = []
        status_control = getattr(self, "media_status_text", None)
        if status_control is not None:
            status_control.value = status_text
            changed_controls.append(status_control)
        position_control = getattr(self, "media_position_text", None)
        if position_control is not None:
            position_control.value = (
                f"{format_time(position)} / {format_time(duration)}"
            )
            changed_controls.append(position_control)
        seek_slider = getattr(self, "media_seek_slider", None)
        if seek_slider is not None:
            seek_slider.max = max(duration, 1.0)
            seek_slider.value = min(position, duration) if duration > 0.0 else 0.0
            changed_controls.append(seek_slider)
        play_button = getattr(self, "media_play_btn", None)
        if play_button is not None:
            play_button.icon = (
                ft.Icons.PAUSE if state["playing"] else ft.Icons.PLAY_ARROW
            )
            play_button.tooltip = messages.get(
                "Pause" if state["playing"] else "Play",
                "Pause" if state["playing"] else "Play",
            )
            changed_controls.append(play_button)
        refresh_media_display = getattr(self, "_refresh_media_file_display", None)
        if callable(refresh_media_display):
            refresh_media_display()
        path_control = getattr(self, "media_path_text", None)
        if path_control is not None:
            changed_controls.append(path_control)
        file_row = getattr(self, "media_file_row", None)
        if file_row is not None:
            changed_controls.append(file_row)
        safe_update = getattr(self, "_safe_update", None)
        if changed_controls and callable(safe_update):
            safe_update(*changed_controls)
        set_transport_enabled = getattr(self, "_set_media_transport_enabled", None)
        if callable(set_transport_enabled):
            set_transport_enabled(running=True)
        return True

    def _persist_media_state(
        self, *, media_path=None, position=None, browser_directory=None
    ):
        if not getattr(self, "_media_session_id", None) and media_path is None:
            return
        state = getattr(self, "_media_runtime_state", None) or {}
        config = getattr(self, "_config", None)
        if media_path is None:
            media_path = state.get("path") or getattr(self, "_media_path", "") or ""
        media_path = str(media_path).strip()
        browser_directory = str(
            browser_directory
            or state.get("browser_path")
            or (config.get("Media Browser Directory") if isinstance(config, dict) else "")
            or ""
        ).strip()
        if position is None:
            position = getattr(self, "_media_resume_position", 0.0)
        try:
            position = float(position)
            if not math.isfinite(position) or position < 0.0:
                position = 0.0
        except (TypeError, ValueError):
            position = 0.0

        settings_path = os.path.join(BASE_DIR, "settings.yaml")
        try:
            settings = read_yaml(settings_path) or {}
        except FileNotFoundError:
            settings = {}
        if not isinstance(settings, dict):
            settings = {}
        if media_path:
            settings["Media Path"] = media_path
        settings["Media Playback Position"] = position
        if state.get("volume") is not None:
            settings["Media Volume"] = state.get("volume")
        settings["Media Muted"] = bool(state.get("muted", False))
        if browser_directory:
            settings["Media Browser Directory"] = browser_directory
        if isinstance(config, dict):
            if media_path:
                config["Media Path"] = media_path
            config["Media Playback Position"] = position
            if state.get("volume") is not None:
                config["Media Volume"] = state.get("volume")
            config["Media Muted"] = bool(state.get("muted", False))
            if browser_directory:
                config["Media Browser Directory"] = browser_directory
        self.media_path = media_path
        self._media_path = media_path
        self.media_resume_position = position
        self._media_resume_position = position
        ok, error = save_yaml(settings_path, settings)
        if not ok:
            logger.warning("Failed to persist media playback state: %s", error)

    def _log_child_line(self, line):
        text = str(line or "").strip()
        if not text:
            return
        # Native renderer stdout can split a line while the panel sends its ack.
        _, marker, controls_message = text.partition("[D2S_OPENXR_CONTROLS] ")
        if marker:
            fields = dict(
                item.split("=", 1)
                for item in controls_message.split()
                if "=" in item
            )
            try:
                revision = int(fields["revision"])
            except (KeyError, ValueError):
                return
            if revision < int(getattr(self, "_openxr_controls_request_revision", 0)):
                return
            self._openxr_controls_request_revision = revision
            if fields.get("status") == "opening":
                return
            if fields.get("status") == "failed":
                self._openxr_controls_pending = False
                self._set_openxr_controls_window_state(False)
                self._set_xr_controls_status("xr_controls_open_failed")
                logger.warning("OpenXR controls window: %s", fields.get("reason", "unavailable"))
                return
            value = fields.get("visible", "").strip().lower()
            pending = getattr(self, "_openxr_controls_pending", False)
            if value in {"0", "1", "true", "false", "yes", "no", "on", "off"}:
                self._openxr_controls_pending = False
                if pending:
                    self._set_xr_controls_status(
                        "xr_controls_opened" if value in {"1", "true", "yes", "on"}
                        else "xr_controls_open_failed"
                    )
            if value in {"1", "true", "yes", "on"}:
                self._set_openxr_controls_window_state(True)
            elif value in {"0", "false", "no", "off"}:
                self._set_openxr_controls_window_state(False)
            return
        if _MIGRAPHX_QUICK_TUNING_WARNING in text.casefold():
            return
        # Tk can emit this native panic while the runtime is exiting if a
        # background Tk thread is being finalized at the same time.  It is
        # not an application failure, and the stack is not useful in the GUI
        # log.  Keep the filter stateful so the complete native stack is
        # hidden, without suppressing unrelated child errors.
        if _TCL_SHUTDOWN_NOISE_MARKER in text.casefold():
            self._tcl_shutdown_noise_active = True
            return
        if getattr(self, "_tcl_shutdown_noise_active", False):
            if text.startswith("Exception Code:") or _TCL_SHUTDOWN_STACK_RE.match(text):
                return
            self._tcl_shutdown_noise_active = False
        if _VULKAN_DESCRIPTOR_DETAIL_RE.match(text):
            if not getattr(self, "_vulkan_descriptor_summary_logged", False):
                self._vulkan_descriptor_summary_logged = True
                child_logger.info(
                    "[VulkanValidation] Descriptor bindings were updated between "
                    "render-pass begin/end; repeated binding details suppressed."
                )
            return
        if _FILAMENT_FRAME_DETAIL_RE.match(text):
            if not getattr(self, "_filament_frame_summary_logged", False):
                self._filament_frame_summary_logged = True
                child_logger.info(
                    "[FilamentBridge] Eye acquire/render/end frame diagnostics "
                    "are active; repeated per-frame details suppressed."
                )
            return
        # stdout and stderr are merged by the child process pipe. A producer
        # can write the next tagged record before the previous record reaches
        # this reader, so split known records before level classification.
        fps_marker = text.find("[FPSBreakdown]", 1)
        if fps_marker > 0:
            self._log_child_line(text[:fps_marker])
            self._log_child_line(text[fps_marker:])
            return
        lower = text.lower()
        mediamtx_level = _MEDIAMTX_LEVEL_RE.match(text)
        if text.startswith(_PROGRESS_PREFIX):
            child_logger.info(text)
        elif text.startswith(_DISPLAY_REFRESH_WARNING_PREFIX):
            return
        elif text.startswith(_BACKEND_STATUS_PREFIX):
            payload_text = text[len(_BACKEND_STATUS_PREFIX):].strip()
            try:
                self._set_backend_status(json.loads(payload_text))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                child_logger.warning("Invalid backend status payload: %s", exc)
        elif text.startswith(_STATUS_PREFIX):
            status_message = text[len(_STATUS_PREFIX):].strip()
            # set_status() owns both GUI mutation and status logging. Logging
            # here as well produced duplicate consecutive status records.
            self.set_status(status_message)
        elif text.startswith("[FPSBreakdown]"):
            child_logger.debug(text)
        elif mediamtx_level is not None:
            level = mediamtx_level.group("level")
            if level == "ERR":
                child_logger.error(text)
            elif level == "WAR":
                child_logger.warning(text)
            elif level == "DBG":
                child_logger.debug(text)
            else:
                child_logger.info(text)
        elif any(token in lower for token in ("traceback", "exception", "error", "failed", "exited with code")):
            child_logger.error(text)
        elif any(token in lower for token in ("warning", "warn")):
            child_logger.warning(text)
        else:
            child_logger.info(text)

    async def _monitor_process_task(self):
        proc = self.process
        if not proc:
            self._diag("monitor_task: proc is None, return")
            return
        self._diag(f"monitor_task started, pid={proc.pid}")
        try:
            if getattr(self, "_media_state_path", None):
                last_media_persist_at = time.monotonic()
                wait_task = asyncio.create_task(proc.wait())
                while not wait_task.done():
                    if self._poll_media_state():
                        now = time.monotonic()
                        if now - last_media_persist_at >= 5.0:
                            self._persist_media_state()
                            last_media_persist_at = now
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(wait_task), timeout=1.0
                        )
                    except asyncio.TimeoutError:
                        pass
                await wait_task
            else:
                await proc.wait()
            self._diag(f"proc.wait returned, rc={proc.returncode}")
        except Exception as e:
            self._diag(f"proc.wait() exception: {e}", error=True)
        finally:
            if getattr(self, "_media_session_id", None):
                self._poll_media_state()
                self._persist_media_state()
                self._media_session_id = None
                self._media_control_path = None
                self._media_state_path = None
            self._diag(f"finally: process is proc={self.process is proc}, returncode={proc.returncode}")
            if self.process is proc:
                self.process = None
            self._refresh_openxr_controls_button()
            self._sync_moonlight_button_state()
            self._starting = False
            if self._calibration_active:
                try:
                    with open(STREAM_CALIBRATION_STATE_FILE, "r", encoding="utf-8") as file:
                        calibration_complete = json.load(file).get("status") == "complete"
                except (OSError, ValueError):
                    calibration_complete = False
                if not calibration_complete:
                    self._restore_precalibration_target()
                    self._close_stream_calibration_dialog()
            code = proc.returncode if proc else None
            try:
                from viewer.window_control import restore_native_cursor_suppression

                # The viewer owns the OS hide count inside the child process.
                # Restore it here as well so startup failures and forced stops
                # cannot leave the desktop pointer invisible.
                restore_native_cursor_suppression(force=True)
            except Exception:
                pass
            user_stop_requested = bool(
                getattr(self, "_user_stop_requested", False)
            )
            if code == 77 and not user_stop_requested:
                # Terminal OpenXR failure (device loss / exhausted reconnects):
                # VDXR cannot re-create an instance in-process, so relaunch the
                # runtime in a fresh process (bounded to avoid a crash loop).
                relaunches = int(getattr(self, "_auto_relaunch_count", 0))
                if relaunches < 2:
                    self._auto_relaunch_count = relaunches + 1
                    self._diag(
                        "child exited rc=77 (OpenXR fatal); auto-relaunching "
                        f"runtime ({self._auto_relaunch_count}/2)",
                        error=True,
                    )
                    _set_console_quick_edit(True)
                    self._set_running_ui(True)
                    self.set_status(
                        UI_MESSAGES[self.locale].get(
                            "Auto Restart",
                            "OpenXR failure - restarting runtime...",
                        ),
                        key="Running",
                    )
                    asyncio.create_task(self._countdown_and_run(2.0))
                    self._diag("auto-relaunch scheduled")
                else:
                    self._diag(
                        "child exited rc=77 twice; auto-relaunch budget "
                        "exhausted - manual restart required",
                        error=True,
                    )
                    self.set_status(
                        UI_MESSAGES[self.locale].get(
                            "Auto Restart Failed",
                            "OpenXR failure repeated - press Start to retry",
                        )
                    )
                    _set_console_quick_edit(True)
                    self._set_running_ui(False)
            elif code and code != 0 and not user_stop_requested:
                self._diag(f"child exited rc={code}; see {LOG_FILE} for details", error=True)
                self.set_status(UI_MESSAGES[self.locale]["exited_with_code"].format(code))
                _set_console_quick_edit(True)
                self._set_running_ui(False)
            else:
                self.set_status(UI_MESSAGES[self.locale]["Stopped"], key="Stopped")
                _set_console_quick_edit(True)
                self._set_running_ui(False)
            self._diag("monitor_task done, status updated")

    # ── stop ──

    def stop_process(self, e=None):
        process = getattr(self, "process", None)
        running = bool(getattr(self, "_starting", False)) or (
            process is not None and getattr(process, "returncode", None) is None
        )
        if not running:
            return
        self._user_stop_requested = True
        self._refresh_stop_button_label()
        self.set_status(UI_MESSAGES[self.locale]["Stopping..."], key="Stopping...")
        future = asyncio.run_coroutine_threadsafe(self._async_stop(), self._loop)
        future.add_done_callback(lambda f: f.exception() if f.exception() else None)

    async def _on_page_close(self, e=None):
        self._closed = True
        if hasattr(self, '_esc_task') and self._esc_task and not self._esc_task.done():
            self._esc_task.cancel()
        if hasattr(self, '_log_poll_task') and self._log_poll_task and not self._log_poll_task.done():
            self._log_poll_task.cancel()
        if (
            hasattr(self, "_instance_activation_task")
            and self._instance_activation_task
            and not self._instance_activation_task.done()
        ):
            self._instance_activation_task.cancel()
        # The browser can reach the completed state just before the user
        # closes the GUI.  The polling task may not have applied the profile
        # to settings.yaml yet, so finish that persistence step synchronously
        # during shutdown instead of losing the selected FPS/bitrates.
        if self._calibration_active:
            try:
                with open(STREAM_CALIBRATION_STATE_FILE, "r", encoding="utf-8") as file:
                    calibration_complete = json.load(file).get("status") == "complete"
            except (OSError, ValueError, TypeError):
                calibration_complete = False
            if calibration_complete:
                await self._apply_stream_calibration_profile()
        if self._calibration_poll_task and not self._calibration_poll_task.done():
            self._calibration_poll_task.cancel()
        await self._async_stop()

    async def _kill_process_tree(self, proc, pid):
        if OS_NAME == "Windows":
            try:
                # Kill the tree while the parent PID still exists. Killing the
                # parent first can orphan MediaMTX and FFmpeg before taskkill
                # has a chance to discover its descendants.
                tree_kill = await asyncio.create_subprocess_exec(
                    "taskkill", "/f", "/t", "/pid", str(pid),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await tree_kill.wait()
            except Exception:
                pass
        else:
            process_group = None
            try:
                import signal
                process_group = os.getpgid(pid)
            except ProcessLookupError:
                process_group = None
            except Exception:
                logger.exception("Failed to signal runtime process group %s", pid)
            if process_group is not None:
                for process_signal, timeout in (
                    (signal.SIGINT, _GRACEFUL_PROCESS_STOP_TIMEOUT_S),
                    (signal.SIGTERM, 2.0),
                ):
                    try:
                        os.killpg(process_group, process_signal)
                    except ProcessLookupError:
                        process_group = None
                        break
                    deadline = time.monotonic() + timeout
                    while time.monotonic() < deadline:
                        try:
                            os.killpg(process_group, 0)
                        except ProcessLookupError:
                            process_group = None
                            break
                        except PermissionError:
                            pass
                        await asyncio.sleep(0.05)
                    if process_group is None:
                        break
                if process_group is not None:
                    try:
                        os.killpg(process_group, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except Exception:
                        logger.exception("Failed to kill runtime process group %s", process_group)
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        try:
                            os.killpg(process_group, 0)
                        except ProcessLookupError:
                            process_group = None
                            break
                        except PermissionError:
                            pass
                        await asyncio.sleep(0.05)
                    if process_group is not None:
                        logger.error("Runtime process group %s remained after SIGKILL", process_group)
        if proc.returncode is None:
            try:
                proc.kill()
            except Exception:
                logger.exception("Failed to kill runtime process %s", pid)
        wait = getattr(proc, "wait", None)
        if callable(wait):
            try:
                await asyncio.wait_for(wait(), timeout=2.0)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                except Exception:
                    logger.exception("Failed to kill unresponsive runtime process %s", pid)
                await wait()

    async def _async_stop(self):
        self._user_stop_requested = True
        self._refresh_stop_button_label()
        graceful_pcvr_stop = (
            OS_NAME == "Windows"
            and getattr(self, "run_mode_key", "") == "OpenXR Link"
            and not self._closed
        )
        if self._stopping:
            if self._closed and self.process and self.process.returncode is None:
                proc = self.process
                self.process = None
                await self._kill_process_tree(proc, proc.pid)
            return
        self._stopping = True
        self._refresh_stop_button_label()
        self._esc_stopped = True
        self._esc_down = None
        self._cancel_starting = True

        if self._proc_lock is not None:
            shutdown_event.set()
            saved_pid = None
            proc = None
            force_kill = False
            async with self._proc_lock:
                proc = self.process
                if proc and proc.returncode is None:
                    saved_pid = proc.pid
                    force_kill = self._closed
                    if not force_kill:
                        try:
                            if OS_NAME == "Windows":
                                os.makedirs(LOG_DIR, exist_ok=True)
                                with open(STOP_REQUEST_FILE, "w", encoding="utf-8") as f:
                                    f.write(str(saved_pid))
                            elif OS_NAME == "Darwin":
                                import signal
                                os.makedirs(LOG_DIR, exist_ok=True)
                                with open(STOP_REQUEST_FILE, "w", encoding="utf-8") as f:
                                    f.write(str(saved_pid))
                                # Signal only the runtime process, NOT its
                                # whole group: MediaMTX and FFmpeg run in the
                                # child's process group, so killpg(SIGINT)
                                # shuts the RTSP server down first and the
                                # FFmpeg publisher dies with "Broken pipe" /
                                # "End of file" errors. The runtime handles
                                # SIGINT itself and stops FFmpeg before
                                # MediaMTX during teardown. Windows/Linux
                                # keep their existing stop behavior.
                                os.kill(saved_pid, signal.SIGINT)
                            else:
                                import signal
                                os.killpg(os.getpgid(saved_pid), signal.SIGINT)
                        except Exception:
                            self._diag(f"graceful stop failed:\n{traceback.format_exc()}", error=True)
                            if graceful_pcvr_stop:
                                # Keep the live child attached so Stop can be retried.
                                self._stopping = False
                                self._esc_stopped = False
                                self._user_stop_requested = False
                                self._refresh_stop_button_label()
                                self.set_status(UI_MESSAGES[self.locale]["Running"], key="Running")
                                return
                            try:
                                proc.terminate()
                            except Exception:
                                self._diag(f"proc.terminate() failed:\n{traceback.format_exc()}", error=True)
                self.process = None

            if saved_pid and proc:
                exited_cleanly = False
                if force_kill:
                    await self._kill_process_tree(proc, saved_pid)
                else:
                    try:
                        await asyncio.wait_for(
                            proc.wait(), timeout=_GRACEFUL_PROCESS_STOP_TIMEOUT_S
                        )
                        exited_cleanly = True
                    except asyncio.TimeoutError:
                        if graceful_pcvr_stop:
                            # A Stop request leaves the child in charge of XR
                            # teardown. Killing a busy graphics client here can
                            # wedge the driver and prevent the next session.
                            self._diag("OpenXR stop waiting for runtime cleanup")
                            await proc.wait()
                            exited_cleanly = True
                        else:
                            exited_cleanly = False
                    except Exception:
                        self._diag(f"proc.wait() exception:\n{traceback.format_exc()}", error=True)
                        exited_cleanly = True
                    if not exited_cleanly:
                        await self._kill_process_tree(proc, saved_pid)
        status_logger.info(UI_MESSAGES[self.locale].get("Runtime stopped", "Stopped"))
        self._starting = False
        self.set_status(UI_MESSAGES[self.locale]["Stopped"], key="Stopped")
        _set_console_quick_edit(True)
        if not self._closed:
            self._set_running_ui(False)
        # Release the log file so it is not locked by the GUI between runs.
        # The next run re-adds the file handler in append mode.
        _release_file_log_handler()

    def _release_file_log_handler_if_idle(self):
        """Free the log file once startup logging is done, unless a run is active."""
        running = getattr(self, "_starting", False) or (
            getattr(self, "process", None) is not None
            and getattr(self.process, "returncode", None) is None
        )
        if not running:
            _release_file_log_handler()

    def _show_log_panel(self):
        panel = getattr(self, "log_panel", None)
        if panel is None:
            return
        panel.visible = True
        if getattr(self, "log_body", None) is not None:
            self.log_body.visible = True
        if getattr(self, "log_toggle_btn", None) is not None:
            self.log_toggle_btn.content.value = "▼"
        if getattr(self, "log_title", None) is not None:
            self.log_title.value = UI_MESSAGES[self.locale].get("Log panel running title", "Running - live log")
            self.log_title.color = None
        self._sync_log_visibility_link()
        self._fit_window_to_content(update=False, resize_window=True)
        self._safe_update(panel, getattr(self, "log_toggle_btn", None), getattr(self, "log_title", None), getattr(self, "log_visibility_link", None))
        try:
            self.page.update()
        except RuntimeError:
            pass

    def _sync_log_visibility_link(self):
        link = getattr(self, "log_visibility_link", None)
        if link is None:
            return
        visible = bool(getattr(getattr(self, "log_panel", None), "visible", False))
        key = "Hide log panel link" if visible else "Show log panel link"
        link.value = UI_MESSAGES[self.locale].get(key, UI_MESSAGES["EN"][key])

    def _set_log_panel_visible(self, visible, save=False, update=True):
        panel = getattr(self, "log_panel", None)
        if panel is None:
            return
        panel.visible = bool(visible)
        self._sync_log_visibility_link()
        # Re-layout within the current window size. Do NOT resize the native
        # window: clicking Run shows the log panel and would otherwise clobber
        # the user's manually chosen size. The explicit "Hide log window" link
        # still fits the window via _resize_window_after_log_visibility_change.
        self._fit_window_to_content(update=update, resize_window=False)
        if save:
            path = os.path.join(BASE_DIR, "settings.yaml")
            cfg = self._config.copy()
            if os.path.exists(path):
                loaded = read_yaml(path) or {}
                cfg.update(loaded)
            cfg["Show Log Panel"] = panel.visible
            self._config.update(cfg)
            save_yaml(path, cfg)
        if update:
            self._safe_update(panel, getattr(self, "log_visibility_link", None))

    def on_log_visibility_link(self, e=None):
        self._set_log_panel_visible(not getattr(self.log_panel, "visible", False), save=True)
        asyncio.create_task(self._resize_window_after_log_visibility_change())

    async def _resize_window_after_log_visibility_change(self):
        await asyncio.sleep(0)
        # Resize width only, keep height stable
        self._fit_window_to_content(update=True, resize_window=True, resize_height=False)
        await asyncio.sleep(0.5)
        self.page.window.max_width = None
        try:
            self.page.window.update()
        except RuntimeError:
            pass

    def _log_color(self, levelno, text=""):
        lower = str(text or "").lower()
        if levelno >= logging.ERROR:
            return ft.Colors.RED
        if levelno >= logging.WARNING:
            return ft.Colors.ORANGE
        if "100%" in lower or "complete" in lower or "finished" in lower or "cache hit" in lower:
            return ft.Colors.GREEN
        if any(token in lower for token in ("download", "model.safetensors", "model download", "depth model")):
            return ft.Colors.BLUE
        if levelno < logging.INFO:
            return ft.Colors.GREY
        return None

    def _format_gui_log_line(self, item):
        return item[3]

    def _log_emoji(self, logger_name, levelno):
        if logger_name != "status":
            return ""
        if levelno >= logging.ERROR:
            return "❌ "
        if levelno >= logging.WARNING:
            return "⚠️ "
        return "✅ "
    def _selected_log_filter(self):
        return getattr(getattr(self, "log_level_dd", None), "value", "ALL") or "ALL"

    def _log_item_matches_filter(self, item):
        value = self._selected_log_filter()
        levelno, name = item[0], item[1]
        if value == "ALL":
            return True
        if value == "STATUS":
            return name == "status"
        if value == "DEBUG":
            return levelno == logging.DEBUG
        if value == "INFO":
            return levelno == logging.INFO
        if value == "WARNING":
            return levelno == logging.WARNING
        if value == "ERROR":
            return levelno == logging.ERROR
        if value == "CRITICAL":
            return levelno == logging.CRITICAL
        return True

    def _make_log_span(self, item, line=None):
        levelno, name, _, _ = item
        line = self._format_gui_log_line(item) if line is None else line
        color = self._log_color(levelno, line)
        style_kwargs = {
            "size": 12,
            "weight": ft.FontWeight.BOLD if name == "status" else ft.FontWeight.NORMAL,
            "height": 1.5,
        }
        if color is not None:
            style_kwargs["color"] = color
        # A trailing newline joins this line into the single selectable log
        # control; without it lines would render inline with the next one.
        return ft.TextSpan(
            text=line + "\n",
            style=ft.TextStyle(**style_kwargs),
        )

    def _sync_log_scroll_extent(self):
        """Size the native log scrollers to the current log lines."""
        body = getattr(self, "log_scroll_body", None)
        horizontal = getattr(self, "log_horizontal_scrollbar", None)
        track = getattr(self, "log_horizontal_track", None)
        log_lines = getattr(self, "log_lines", None)
        if body is None or horizontal is None or track is None or log_lines is None:
            return
        lines = list(log_lines.spans or [])
        viewport_width = float(getattr(self, "_log_viewport_width", 0.0) or 0.0)
        max_chars = 0
        for span in lines:
            line = str(getattr(span, "text", "") or "")
            line = line.rstrip("\n")
            max_chars = max(max_chars, sum(30 if ord(ch) > 127 else 20 for ch in line))
        target_height = 20 * max(len(lines), 1)
        target_width = max(240, max_chars + 32)
        wants_horizontal = viewport_width <= 0 or target_width > viewport_width + 1
        if horizontal.visible != wants_horizontal:
            horizontal.visible = wants_horizontal
        offset = max(0.0, float(getattr(self, "_log_horizontal_offset", 0.0) or 0.0))
        offset = min(offset, max(0.0, target_width - S(24)))
        self._log_horizontal_offset = offset
        if abs(float(body.height or 0) - target_height) > 0.5:
            body.height = target_height
        if abs(float(body.width or 0) - target_width) > 0.5:
            body.width = target_width
            log_lines.width = target_width
        if abs(float(track.width or 0) - target_width) > 0.5:
            track.width = target_width
        body.offset = ft.Offset(-offset / max(target_width, 1), 0)

    def on_log_scroll_size_change(self, e):
        width = max(0.0, float(getattr(e, "width", 0.0) or 0.0))
        if abs(width - float(getattr(self, "_log_viewport_width", 0.0) or 0.0)) <= 0.5:
            return
        self._log_viewport_width = width
        self._sync_log_scroll_extent()
        self._safe_update(getattr(self, "log_horizontal_scrollbar", None), getattr(self, "log_scroll_body", None))

    def on_log_horizontal_scrollbar(self, e):
        """Translate the native horizontal scrollbar movement to the log body."""
        body = getattr(self, "log_scroll_body", None)
        if body is None:
            return
        pixels = max(0.0, float(getattr(e, "pixels", 0.0) or 0.0))
        self._log_horizontal_offset = pixels
        body.offset = ft.Offset(-pixels / max(float(body.width or 1), 1), 0)
        self._safe_update(body)

    def _append_log_span(self, span):
        log_text = getattr(self, "log_lines", None)
        if log_text is None:
            return
        if log_text.spans is None:
            log_text.spans = []
        log_text.spans.append(span)
        if len(log_text.spans) > 1000:
            kept_spans = log_text.spans[-500:]
            log_text.spans = kept_spans
            progress_spans = getattr(self, "_progress_log_spans", {})
            kept_ids = {id(item) for item in kept_spans}
            self._progress_log_spans = {
                key: value for key, value in progress_spans.items() if id(value) in kept_ids
            }

    def _progress_event(self, item):
        levelno, name, _, formatted = item
        if levelno >= logging.ERROR or name not in ("child", "stdout"):
            return None
        parsed = _LOG_FILE_LINE_RE.match(formatted)
        message = parsed.group("message") if parsed else formatted
        text = _ANSI_RE.sub("", message).replace("\r", "").strip()
        if _PROGRESS_PREFIX not in text:
            return self._tqdm_progress_event(text)
        text = text[text.index(_PROGRESS_PREFIX):]
        try:
            return json.loads(text[len(_PROGRESS_PREFIX):])
        except Exception:
            return None

    def _tqdm_progress_event(self, text):
        match = _PROGRESS_PERCENT_RE.search(text)
        if not match or "|" not in text or "/" not in text:
            return None
        desc = text[:match.start()].strip(" :-|") or "Progress"
        amount = _TQDM_AMOUNT_RE.search(text)
        timing = _TQDM_TIMING_RE.search(text)
        return {
            "desc": desc,
            "percent": max(0.0, min(100.0, float(match.group("percent")))),
            "downloaded": amount.group("completed").strip() if amount else "",
            "size": amount.group("total").strip() if amount else "",
            "speed": (timing.group("speed") or "").strip() if timing else "",
            "eta": (timing.group("eta") or "00:00").strip() if timing else "",
        }

    def _update_download_progress(self, data):
        panel = getattr(self, "download_progress_panel", None)
        if panel is None:
            return
        self._download_progress_payload = data
        locale = getattr(self, "locale", "EN")
        percent = data.get("percent")
        desc = translate_status(data.get("desc") or "Download", locale)
        completed = translate_status(data.get("downloaded"), locale)
        total = translate_status(data.get("size"), locale)
        speed = translate_status(data.get("speed"), locale)
        eta = translate_status(data.get("eta"), locale)
        failed = data.get("state") == "failed"
        value = 0.0 if failed else None if percent is None else max(0.0, min(1.0, float(percent) / 100.0))
        done = percent is not None and float(percent) >= 100.0
        color = ft.Colors.RED if failed else ft.Colors.GREEN if done else ft.Colors.BLUE
        panel.visible = True
        self.download_progress_title.value = desc
        self.download_progress_title.color = color
        self.download_progress_percent.value = (
            translate_status("Operation failed", locale)
            if failed else "" if percent is None else f"{float(percent):.1f}%"
        )
        self.download_progress_percent.color = color
        self.download_progress_bar.value = value
        self.download_progress_bar.color = color
        eta_label = translate_status("ETA", locale)
        self.download_progress_detail.value = (
            translate_status(f"Elapsed {data.get('elapsed') or '00:00'}", locale)
            if data.get("unit") == "activity"
            else f"{completed} / {total}  {speed}  {eta_label} {eta}".strip()
        )
        self.download_progress_detail.color = color if done or failed else ft.Colors.GREY

    def _progress_log_line(self, item):
        levelno, name, _, formatted = item
        if levelno >= logging.WARNING or name not in ("child", "stdout"):
            return None
        marker = "] "
        message = formatted.split(marker, 2)[-1] if marker in formatted else formatted
        text = _ANSI_RE.sub("", message).replace("\r", "").strip()
        match = _PROGRESS_PERCENT_RE.search(text)
        if not match or not any(token in text for token in ("|", "/", "it/s", "ETA", "Downloading", "Exporting", "Building", "Saving", "Runtime preparation")):
            return None
        percent = max(0.0, min(100.0, float(match.group("percent"))))
        desc = text[:match.start()].strip(" :-|")
        if not desc:
            desc = "Progress"
        key = re.sub(r"\s+", " ", desc)
        return key, f"{desc} {percent:5.1f}%"

    def _append_log_item(self, item):
        if not self._log_item_matches_filter(item):
            return
        event = self._progress_event(item)
        if event is not None:
            self._update_download_progress(event)
            return
        progress = self._progress_log_line(item)
        if progress is not None:
            key, line = progress
            progress_spans = getattr(self, "_progress_log_spans", {})
            existing = progress_spans.get(key)
            if existing is not None:
                existing.text = line + "\n"
                return
            span = self._make_log_span(item, line)
            progress_spans[key] = span
            self._progress_log_spans = progress_spans
            self._append_log_span(span)
            return
        self._append_log_span(self._make_log_span(item))

    async def _poll_log_queue(self):
        while not self._closed:
            handler = getattr(self, "gui_log_handler", None)
            log_lines = getattr(self, "log_lines", None)
            if handler is None or log_lines is None:
                await asyncio.sleep(0.1)
                continue
            changed = False
            try:
                for _ in range(100):
                    item = handler.queue.get_nowait()
                    try:
                        self._append_log_item(item)
                        if item[0] >= logging.ERROR:
                            self._set_log_problem_state()
                    except Exception:
                        logger.exception("GUI log queue item skipped")
                    changed = True
            except queue.Empty:
                pass
            if changed:
                self._sync_log_scroll_extent()
                self._safe_update(
                    getattr(self, "log_viewport", None),
                    getattr(self, "log_scroll_row", None),
                    getattr(self, "log_scroll_body", None),
                    getattr(self, "log_horizontal_scrollbar", None),
                    getattr(self, "log_horizontal_track", None),
                    log_lines,
                    getattr(self, "download_progress_panel", None),
                    getattr(self, "log_title", None),
                    getattr(self, "report_issue_btn", None),
                )
            await asyncio.sleep(0.1)

    def _set_log_problem_state(self):
        if getattr(self, "log_title", None) is None:
            return
        self.log_title.value = UI_MESSAGES[self.locale].get("Log panel error title", "Issue detected - check logs")
        self.log_title.color = ft.Colors.RED
        if getattr(self, "report_issue_btn", None) is not None:
            self.report_issue_btn.visible = True

    def on_log_toggle(self, e=None):
        self.log_body.visible = not self.log_body.visible
        self.log_toggle_btn.content.value = "▼" if self.log_body.visible else "▶"
        self._fit_window_to_content()
        self._safe_update(self.log_toggle_btn, self.log_body)

    def on_log_level_filter(self, e=None):
        self.log_lines.spans = []
        self._progress_log_spans.clear()
        if getattr(self, "download_progress_panel", None) is not None:
            self.download_progress_panel.visible = False
        items = _read_log_file_items()
        handler = getattr(self, "gui_log_handler", None)
        if not items and handler is not None:
            value = getattr(getattr(self, "log_level_dd", None), "value", "ALL")
            items = list(getattr(handler, "status_cache", [])) if value == "STATUS" else list(getattr(handler, "cache", []))
            if value == "ALL" and not any(item[1] == "status" for item in items):
                items.extend(getattr(handler, "status_cache", []))
        for item in items:
            self._append_log_item(item)
        self._sync_log_scroll_extent()
        self._safe_update(
            getattr(self, "log_viewport", None),
            getattr(self, "log_scroll_row", None),
            getattr(self, "log_scroll_body", None),
            getattr(self, "log_horizontal_scrollbar", None),
            getattr(self, "log_horizontal_track", None),
            self.log_lines,
        )

    def on_log_clear(self, e=None):
        self.log_lines.spans = []
        self._progress_log_spans.clear()
        handler = getattr(self, "gui_log_handler", None)
        if handler is not None:
            handler.cache.clear()
            if hasattr(handler, "status_cache"):
                handler.status_cache.clear()
            while True:
                try:
                    handler.queue.get_nowait()
                except queue.Empty:
                    break
        if getattr(self, "log_title", None) is not None:
            self.log_title.value = UI_MESSAGES[self.locale].get("Log panel title", "Run Log")
            self.log_title.color = None
        self._sync_log_scroll_extent()
        self._safe_update(
            getattr(self, "log_viewport", None),
            getattr(self, "log_scroll_row", None),
            getattr(self, "log_scroll_body", None),
            getattr(self, "log_horizontal_scrollbar", None),
            getattr(self, "log_horizontal_track", None),
            self.log_lines,
            getattr(self, "download_progress_panel", None),
            getattr(self, "log_title", None),
        )

    def on_report_issue(self, e=None):
        handler = getattr(self, "gui_log_handler", None)
        try:
            lines = [
                "=== Desktop2Stereo Bug Report ===",
                f"Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"OS: {platform.platform()}",
                f"Device: {getattr(getattr(self, 'device_dd', None), 'value', '')}",
                f"Run Mode: {getattr(self, 'run_mode_key', '')}",
                f"Depth Model: {getattr(self, 'current_model_name', '')}",
                "",
                "=== Last log lines ===",
            ]
            if handler is not None:
                for item in list(handler.cache)[-200:]:
                    lines.append(self._format_gui_log_line(item))
            lines.extend(["", "=== Config ===", json.dumps(
                {k: v for k, v in getattr(self, "_config", {}).items() if k != "Model List"},
                indent=2,
                ensure_ascii=False,
            )])
            text = "\n".join(lines)
            try:
                import pyperclip
                pyperclip.copy(text)
            except ImportError:
                if OS_NAME == "Windows":
                    subprocess.run("clip", input=text, text=True, shell=True)
                elif OS_NAME == "Darwin":
                    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=False)
                else:
                    raise RuntimeError("pyperclip is required to copy the log")
            self.set_status(UI_MESSAGES[self.locale].get("Bug report copied to clipboard!", "Bug report copied to clipboard!"))
        except Exception as exc:
            logger.exception("Failed to build bug report")
            self.set_status(str(exc))

    def on_open_log_file(self, e=None):
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            if not os.path.exists(LOG_FILE):
                open(LOG_FILE, "a", encoding="utf-8").close()
            if OS_NAME == "Windows":
                subprocess.Popen(
                    ["explorer", f"/select,{os.path.normpath(LOG_FILE)}"]
                )
            elif OS_NAME == "Darwin":
                subprocess.Popen(["open", "-R", LOG_FILE])
            else:
                subprocess.Popen(["xdg-open", LOG_DIR])
            self.set_status(UI_MESSAGES[self.locale].get("Opening log folder", "Opening log folder"))
        except Exception as exc:
            logger.exception("Failed to open log folder")
            self.set_status(str(exc))

    # ── reset ──

    def reset_defaults(self, e):
        current_locale = self.locale
        current_device_label = self.device_dd.value
        current_device_idx = self.device_label_to_index.get(current_device_label, DEFAULTS["Computing Device"])
        current_primary = get_primary_monitor_index()
        is_nvidia_cuda = (
            devices_module.is_gpu_device_label(current_device_label)
            and not devices_module.is_rocm_device_label(current_device_label)
        )
        dynamic_defaults = DEFAULTS.copy()
        dynamic_defaults["Monitor Index"] = current_primary
        dynamic_defaults["Depth Model"] = (
            "Distill-Any-Depth-Base"
            if "Distill-Any-Depth-Base" in DEFAULT_MODEL_LIST
            else default_base_depth_model()
        )
        dynamic_defaults["CoreML"] = default_coreml_enabled(OS_NAME)
        # Reset uses the Cinema preset with hole filling disabled.
        dynamic_defaults["Hole Fill Mode"] = "none"
        dynamic_defaults["Run Mode"] = getattr(self, "run_mode_key", "Local Viewer")
        dynamic_defaults["XR Preview Window"] = False
        if is_nvidia_cuda:
            dynamic_defaults["torch.compile"] = True
            dynamic_defaults["TensorRT"] = True
        elif devices_module.is_rocm_device_label(current_device_label):
            dynamic_defaults["MIGraphX"] = True
        self.apply_config(dynamic_defaults, keep_optional=False)
        self.locale = current_locale
        self.lang_dd.value = "English" if current_locale == "EN" else "简体中文"
        self.device_dd.value = current_device_label
        self._config["Language"] = current_locale
        self._config["Computing Device"] = current_device_idx
        self.update_ui_texts()
        self._sync_visibility()
        self.on_device_change(None)
        self.auto_enable_optimizers_based_on_device()
        self._fit_window_to_content(update=True, resize_window=True)

    # ── URL actions ──

    def preview_in_browser(self, e):
        try:
            import webbrowser
            url = self.stream_url_tf.value
            if not url.startswith(("http://", "https://")):
                self.set_status(UI_MESSAGES[self.locale]["invalid_url_scheme"].format(url))
                return
            webbrowser.open(url)
            self.set_status(f"{UI_MESSAGES[self.locale]['Opening URL in browser']}: {url}")
        except Exception as ex:
            self.set_status(UI_MESSAGES[self.locale]["error_preview"].format(ex))

    def copy_url_to_clipboard(self, e):
        url = self.stream_url_tf.value
        if url:
            try:
                import pyperclip
                pyperclip.copy(url)
            except ImportError:
                if OS_NAME == "Windows":
                    subprocess.run("clip", input=url, text=True, shell=True)
                elif OS_NAME == "Darwin":
                    subprocess.run("pbcopy", input=url, text=True)
            self.set_status(UI_MESSAGES[self.locale]["url_copied"], key="url_copied")
            asyncio.create_task(self._fade_status(2.0))

    async def _fade_status(self, delay):
        await asyncio.sleep(delay)
        self.set_status("", key="")

    # ── ESC long-press monitoring ──

    VK_ESC = 0x1B

    def _run_active(self) -> bool:
        return bool(getattr(self, "_starting", False)) or (
            getattr(self, "process", None) is not None
            and getattr(self.process, "returncode", None) is None
        )

    async def _esc_poll_task(self):
        if OS_NAME == "Windows":
            user32 = ctypes.windll.user32
            try:
                while not self._closed:
                    await asyncio.sleep(0.2)
                    if self._closed:
                        break
                    if user32.GetAsyncKeyState(self.VK_ESC) & 0x8000:
                        if self._esc_down is None:
                            self._esc_down = time.time()
                        elif not self._esc_stopped and (time.time() - self._esc_down >= 3.0):
                            self._esc_stopped = True
                            self._esc_down = None
                            self.set_status(UI_MESSAGES[self.locale]["esc_stop"])
                            asyncio.ensure_future(self._async_stop())
                    else:
                        if self._esc_down is not None:
                            self._esc_down = None
                            self._esc_stopped = False
            except asyncio.CancelledError:
                pass
            return
        # macOS/Linux: Flet's page.on_keyboard_event needs page focus and is
        # unreliable there, so monitor the ESC key globally with pynput (the
        # same "works regardless of window focus" behavior as GetAsyncKeyState
        # on Windows). Requires Accessibility permission on macOS; when pynput
        # is unavailable the Flet _on_key path remains as a fallback.
        try:
            from pynput import keyboard as _pynput_keyboard
        except Exception:
            return
        state = {"down": False, "down_at": None}

        def on_press(key):
            if key == _pynput_keyboard.Key.esc:
                state["down"] = True
                if state["down_at"] is None:
                    state["down_at"] = time.time()

        def on_release(key):
            if key == _pynput_keyboard.Key.esc:
                state["down"] = False
                state["down_at"] = None

        listener = _pynput_keyboard.Listener(on_press=on_press, on_release=on_release)
        try:
            listener.start()
        except Exception:
            return  # e.g. no Accessibility permission; Flet _on_key fallback
        if OS_NAME == "Darwin":
            try:
                from ApplicationServices import AXIsProcessTrusted

                if not AXIsProcessTrusted():
                    print(
                        "[GUI] macOS Accessibility permission is not granted: "
                        "hold-ESC-to-stop listens only while this window is "
                        "focused. Grant Accessibility to the app in System "
                        "Settings > Privacy & Security so ESC works globally.",
                        flush=True,
                    )
            except Exception:
                pass
        try:
            while not self._closed:
                await asyncio.sleep(0.2)
                if not state["down"]:
                    if self._esc_down is not None:
                        self._esc_down = None
                        self._esc_stopped = False
                    continue
                if not self._run_active():
                    continue
                if state["down_at"] is None:
                    continue
                if not self._esc_stopped and (time.time() - state["down_at"] >= 3.0):
                    self._esc_stopped = True
                    state["down"] = False
                    state["down_at"] = None
                    self.set_status(UI_MESSAGES[self.locale]["esc_stop"])
                    asyncio.ensure_future(self._async_stop())
        except asyncio.CancelledError:
            pass
        finally:
            try:
                listener.stop()
            except Exception:
                pass

    def _on_key(self, e: ft.KeyboardEvent):
        if (
            getattr(self, "_moonlight_pair_dialog_open", False)
            and getattr(e, "key", "") in {"Enter", "Return", "NumpadEnter"}
            and str(getattr(self.moonlight_pin_tf, "value", "") or "").strip()
        ):
            self.submit_moonlight_pairing()
            return
        if e.key != "Esc" or self._esc_stopped or OS_NAME == "Windows":
            return
        now = time.time()
        if self._esc_down is None:
            self._esc_down = now
            asyncio.create_task(self._esc_watch_task())
        elif now - self._esc_down >= 3.0:
            self._esc_stopped = True
            self._esc_down = None
            self.set_status(UI_MESSAGES[self.locale]["esc_stop"])
            asyncio.ensure_future(self._async_stop())

    async def _esc_watch_task(self):
        try:
            for _ in range(60):
                await asyncio.sleep(0.05)
                if self._esc_down is None or self._esc_stopped or self._closed:
                    return
                if time.time() - self._esc_down >= 3.0:
                    self._esc_stopped = True
                    self._esc_down = None
                    self.set_status(UI_MESSAGES[self.locale]["esc_stop"])
                    asyncio.ensure_future(self._async_stop())
                    return
        except asyncio.CancelledError:
            pass
