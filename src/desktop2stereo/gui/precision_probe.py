"""Isolated capability discovery; native accelerator imports can hold the GIL."""

import contextlib
import json
import sys
from dataclasses import asdict
from pathlib import Path


def main() -> None:
    request = json.loads(sys.argv[1])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    # Optional runtimes sometimes print diagnostics during import.
    with contextlib.redirect_stdout(sys.stderr):
        from stereo_runtime.gpu_capabilities import detect_gpu_profile, precision_capabilities

        profile = detect_gpu_profile(request["device"], device_index=request["device_index"])
        capabilities = precision_capabilities(
            profile,
            backend=request["backend"],
            model_name=request["model_name"],
            long_edge=request["long_edge"],
        )
    print(json.dumps({"profile": asdict(profile), "capabilities": [asdict(cap) for cap in capabilities]}))


if __name__ == "__main__":
    main()
