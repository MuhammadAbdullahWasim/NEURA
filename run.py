"""
run.py: production-safe entry point for the Flask web app.

Preferred over running flask_app/app.py directly.
Differences from app.py __main__:
  - Sets KMP_DUPLICATE_LIB_OK before any torch import (prevents OpenMP crash)
  - debug=False disables the Werkzeug file-watcher that kills nnU-Net mid-inference
  - use_reloader=False prevents watchdog from restarting on torch dynamo cache writes
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys, socket, threading, webbrowser
from pathlib import Path

_proj = Path(__file__).resolve().parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))


def _load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env into the environment (existing values win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value.strip():
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(_proj / ".env")

from flask_app.app import create_app  # noqa: E402  (needs the environment loaded first)


def _pick_port(start: int = 5000, tries: int = 20) -> int:
    """Return the first available TCP port on 127.0.0.1 in [start, start+tries)."""
    for p in range(start, start + tries):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError(f"No free port found in {start} to {start + tries - 1}")


if __name__ == "__main__":
    host = os.environ.get("NEURA_HOST", "127.0.0.1")
    port = int(os.environ.get("NEURA_PORT", 0)) or _pick_port()
    url  = f"http://127.0.0.1:{port}"

    if "--no-browser" not in sys.argv and host == "127.0.0.1":
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    print(f"\n  NEURA running at {url}")
    print( "  Your browser should open automatically once the server is ready.\n")

    app = create_app()
    app.run(
        host=host,
        port=port,
        debug=False,
        use_reloader=False,
        threaded=True,
    )
