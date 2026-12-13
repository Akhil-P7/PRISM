"""Start the Space command, check its health endpoint, then stop our process."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def check_start(task: str) -> None:
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "frontend/app.py",
        "--server.port=7860",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--server.enableXsrfProtection=false",
        "--browser.gatherUsageStats=false",
    ]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            command, cwd=root, stdout=log, stderr=log, creationflags=flags
        )
        try:
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(
                        "http://localhost:7860/_stcore/health", timeout=1
                    ) as response:
                        healthy = response.read().decode() == "ok"
                    if healthy:
                        time.sleep(0.5)
                        if process.poll() is None:
                            path = root / "evaluation" / "boot_checks.json"
                            results = (
                                json.loads(path.read_text()) if path.exists() else {}
                            )
                            results[task] = {"health": "ok", "command": command[2:]}
                            path.write_text(json.dumps(results, indent=2) + "\n")
                            print(f"{task}: Streamlit health ok")
                            return
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(0.25)
            log.seek(0)
            raise RuntimeError(log.read().decode(errors="replace"))
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    check_start(parser.parse_args().task)
