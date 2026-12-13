"""Check that the Space command starts and that the app pages actually run.

Two checks, recorded in evaluation/boot_checks.json:

1. ``health``: start the exact Space command and poll ``/_stcore/health``. This only
   proves the Streamlit server process came up; Streamlit does not execute the page
   script until a browser session connects.
2. ``apptest``: execute ``frontend/app.py`` and ``frontend/pages/insights.py`` with
   ``streamlit.testing.v1.AppTest`` in a fresh interpreter whose ``sys.path`` has the
   project root removed (the local venv adds it through an editable-install ``.pth``
   file, which the Docker image does not have). This catches import errors such as the
   T03 ``ModuleNotFoundError: frontend`` and exceptions raised while rendering.
"""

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

PAGES = ("frontend/app.py", "frontend/pages/insights.py")

# Runs in a child interpreter. The project root is stripped from sys.path so the
# pages must make themselves importable, as they must inside the Docker image.
APPTEST_CHILD = """
import json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != root]
from streamlit.testing.v1 import AppTest
report = {}
for page in sys.argv[2:]:
    # Multipage apps must start from the entrypoint; sub-pages are reached with
    # switch_page so st.page_link targets are registered as they are in the browser.
    at = AppTest.from_file(str(root / "frontend/app.py"), default_timeout=300).run()
    if page != "frontend/app.py" and not at.exception:
        at.switch_page(page.removeprefix("frontend/")).run()
    report[page] = {
        "exceptions": [e.value for e in at.exception],
        "errors": [e.value for e in at.error],
    }
print("\\nAPPTEST_JSON " + json.dumps(report))
"""


def run_apptest(root: Path) -> dict:
    """Execute each page once in an isolated interpreter and return its errors."""
    report: dict = {}
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for page in PAGES:  # one interpreter per page so path inserts cannot leak
        with tempfile.TemporaryDirectory() as scratch:
            completed = subprocess.run(
                [sys.executable, "-c", APPTEST_CHILD, str(root), page],
                cwd=scratch,
                capture_output=True,
                text=True,
                timeout=900,
                env=env,
            )
        if completed.returncode != 0:
            report[page] = {"exceptions": [completed.stderr[-4000:]], "errors": []}
        else:
            marked = [
                line[len("APPTEST_JSON ") :]
                for line in completed.stdout.splitlines()
                if line.startswith("APPTEST_JSON ")
            ]
            report.update(json.loads(marked[-1]))
    return report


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
                            pages = run_apptest(root)
                            failed = any(
                                r["exceptions"] or r["errors"] for r in pages.values()
                            )
                            results[task] = {
                                "health": "ok",
                                "command": command[2:],
                                "apptest_without_project_root_on_path": pages,
                                "apptest_passed": not failed,
                            }
                            path.write_text(json.dumps(results, indent=2) + "\n")
                            if failed:
                                raise RuntimeError(json.dumps(pages, indent=2))
                            print(f"{task}: health ok; pages ran without errors")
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
