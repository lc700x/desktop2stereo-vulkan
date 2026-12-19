import os

import yaml


def resolve_settings_path(path="settings.yaml"):
    """Resolve an explicit per-process override for the standard settings file."""
    read_override = os.environ.get("D2S_SETTINGS_READ_PATH", "").strip()
    if read_override and os.path.basename(os.fspath(path)).casefold() == "settings.yaml":
        return os.path.abspath(os.path.expanduser(read_override))
    return path if os.path.isabs(path) else os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", os.fspath(path))
    )


def read_yaml(path):
    path = resolve_settings_path(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError:
        try:
            with open(path, "r", encoding="gbk") as f:
                return yaml.safe_load(f) or {}
        except Exception as exc:
            print(f"Failed to load settings.yaml with GBK encoding: {exc}")
            return {}


def load_settings(path="settings.yaml"):
    return read_yaml(resolve_settings_path(path))
