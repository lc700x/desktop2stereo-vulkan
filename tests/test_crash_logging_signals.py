import signal
import subprocess
import sys

import pytest
from path_config import APP_ROOT


@pytest.mark.skipif(sys.platform == "win32", reason="faulthandler.register is POSIX-only")
def test_sigterm_dumps_the_stacks_and_still_stops_the_runtime(tmp_path):
    script = (
        "import os, signal, sys, time\n"
        f"sys.path.insert(0, {str(APP_ROOT)!r})\n"
        "from app_runtime.bootstrap import _install_crash_logging\n"
        "_install_crash_logging()\n"
        "os.kill(os.getpid(), signal.SIGTERM)\n"
        "time.sleep(5)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        env={"D2S_CRASH_LOG_DIR": str(tmp_path)},
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == -signal.SIGTERM
    assert "most recent call first" in (tmp_path / "runtime-crash.log").read_text(encoding="utf-8")
