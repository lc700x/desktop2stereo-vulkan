import os
import subprocess
import sys
from pathlib import Path

import pytest

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "desktop2stereo"


@pytest.mark.skipif(os.name != "nt", reason="Windows console behaviour")
def test_pythonw_runtime_gets_a_windowless_console():
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.exists():
        pytest.skip("pythonw.exe is not available")
    code = (
        "import ctypes, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from app_runtime.bootstrap import _attach_windowless_console\n"
        "k = ctypes.windll.kernel32\n"
        "before = k.GetConsoleCP()\n"
        "_attach_windowless_console()\n"
        "print(before, bool(k.GetConsoleCP()), k.GetConsoleWindow())\n"
    )

    result = subprocess.run(
        [str(pythonw), "-c", code, str(SOURCE_ROOT)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    assert result.stdout.split() == ["0", "True", "0"]
