from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import yaml


DEFAULT_VALUES = (
    ("Depth Model", "Distill-Any-Depth-Base"),
    ("Depth Resolution", "518"),
    ("XR Preview Window", "false"),
)


def update_settings(path: Path) -> bool:
    path = Path(path)
    original = path.read_bytes()
    has_bom = original.startswith(b"\xef\xbb\xbf")
    text = original.decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in text else "\n"
    changed = False
    for key, value in DEFAULT_VALUES:
        pattern = re.compile(rf"(?m)^{re.escape(key)}\s*:.*$")
        updated, count = pattern.subn(f"{key}: {value}", text, count=1)
        if count:
            changed = changed or updated != text
            text = updated
        else:
            text = text.rstrip("\r\n") + newline + f"{key}: {value}" + newline
            changed = True

    parsed = yaml.safe_load(text)
    expected = {
        "Depth Model": "Distill-Any-Depth-Base",
        "Depth Resolution": 518,
        "XR Preview Window": False,
    }
    if not isinstance(parsed, dict) or any(parsed.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Updated settings failed validation: {path}")
    if not changed:
        return False

    payload = text.encode("utf-8")
    if has_bom:
        payload = b"\xef\xbb\xbf" + payload
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Set the v3.0beta04 portable defaults.")
    parser.add_argument("--settings", type=Path, required=True)
    args = parser.parse_args()
    changed = update_settings(args.settings)
    print(f"Portable settings defaults {'updated' if changed else 'already set'}: {args.settings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
