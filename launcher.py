import os
import subprocess
import sys

APP_DIR = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
PYW = os.environ.get("RVE_PYW") or os.path.join(os.path.expanduser("~"), ".venv", "Scripts", "pythonw.exe")
MAIN = os.path.join(APP_DIR, "main.py")
LOG = os.path.join(APP_DIR, "launcher_error.log")


def die(msg):
    with open(LOG, "w", encoding="utf-8") as f:
        f.write(msg)
    raise SystemExit(1)


if not os.path.isfile(PYW):
    die(f"pythonw.exe not found: {PYW}")
if not os.path.isfile(MAIN):
    die(f"main.py not found: {MAIN}")

subprocess.Popen([PYW, MAIN], cwd=APP_DIR)
