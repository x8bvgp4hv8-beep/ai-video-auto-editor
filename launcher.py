"""Desktop launcher — opens the Streamlit UI in a native macOS window.

What happens when you run this:

    1. We find a free TCP port on localhost (so we don't collide with
       another process or with a Streamlit you launched manually).
    2. We start `streamlit run ui_app.py` as a child process — with
       --server.headless=true so it doesn't try to open a browser tab.
    3. We poll the port until Streamlit is ready to serve requests.
    4. We open a pywebview window pointing at http://localhost:<port>/.
       The window uses macOS's WKWebView under the hood — no browser
       chrome, looks like any other Mac app.
    5. When the user closes the window, we cleanly terminate the
       Streamlit child process and exit.

Why this approach instead of bundling with PyInstaller:
    - Streamlit + faster-whisper + ctranslate2 + FFmpeg is a really
      tough combo to bundle into one .app file. Real attempts often
      fail in obscure ways on a different Mac.
    - This approach keeps Python + venv visible — much easier to debug
      "why doesn't it start on my brother's machine" because you can
      look at the terminal output.
    - We can graduate to PyInstaller later once everything is stable.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

APP_NAME = "AI Video Auto-Editor"
APP_ROOT = Path(__file__).resolve().parent
UI_SCRIPT = APP_ROOT / "ui_app.py"
STREAMLIT_READY_TIMEOUT = 60   # seconds
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 950


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_free_port() -> int:
    """Ask the kernel for any free TCP port and return it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_server(port: int, timeout: float) -> bool:
    """Poll localhost:port until something accepts a connection, or timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except (ConnectionRefusedError, OSError):
            time.sleep(0.2)
    return False


def start_streamlit(port: int) -> subprocess.Popen:
    """Spawn streamlit as a child process bound to `port`.

    `--server.headless=true` prevents Streamlit from opening its own
    browser tab. `--browser.gatherUsageStats=false` suppresses the
    anonymous-usage prompt on first run.
    """
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(UI_SCRIPT),
        "--server.headless=true",
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--browser.gatherUsageStats=false",
        "--server.fileWatcherType=none",   # don't reload on file change
        "--server.maxUploadSize=2048",     # 2 GB upload cap
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(APP_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    if not UI_SCRIPT.exists():
        print(f"❌ Не нашёл ui_app.py рядом с launcher.py ({UI_SCRIPT})",
              file=sys.stderr)
        return 1

    # Lazy import — keep launcher importable for tests even without pywebview.
    try:
        import webview  # type: ignore
    except ImportError:
        print("❌ Библиотека pywebview не установлена. Запусти:", file=sys.stderr)
        print("   pip install -r requirements.txt", file=sys.stderr)
        return 1

    port = find_free_port()
    print(f"🚀 Стартую {APP_NAME} на порту {port}…")
    proc = start_streamlit(port)

    try:
        # Pump some startup logs to our stdout so the user sees progress.
        print("⏳ Жду пока Streamlit поднимется…")
        if not wait_for_server(port, STREAMLIT_READY_TIMEOUT):
            print(f"❌ Streamlit не ответил за {STREAMLIT_READY_TIMEOUT} сек.")
            # Dump child output for debugging
            if proc.stdout:
                print(proc.stdout.read())
            return 2

        print(f"🪟 Открываю окно ({WINDOW_WIDTH}×{WINDOW_HEIGHT})")
        webview.create_window(
            title=APP_NAME,
            url=f"http://127.0.0.1:{port}",
            width=WINDOW_WIDTH,
            height=WINDOW_HEIGHT,
            min_size=(1000, 700),
        )
        # webview.start() blocks until the user closes the window.
        webview.start()
        print("👋 Окно закрыто — выключаю Streamlit…")
        return 0
    finally:
        # Make sure Streamlit doesn't keep running after the window closes.
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
