import logging
import os
import subprocess
import sys
import time

logger = logging.getLogger(__name__)


def snapshot(root):
    """Return a map of watched .py file paths to their mtimes."""
    mtimes = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in {"__pycache__", ".git", ".venv", "venv", "env"}
        ]
        for name in filenames:
            if not name.endswith(".py"):
                continue
            path = os.path.join(dirpath, name)
            try:
                mtimes[path] = os.path.getmtime(path)
            except OSError:
                pass
    return mtimes


def stop_process(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_with_reload(script_path, arguments):
    root = os.path.dirname(os.path.abspath(script_path))
    script_path = os.path.abspath(script_path)
    cmd = [sys.executable, "-u", script_path]
    cmd.extend(arg for arg in arguments if arg != "--reload")

    logger.info("Reload mode enabled. Watching for Python file changes.")
    process = subprocess.Popen(cmd, cwd=root)
    last = snapshot(root)

    try:
        while True:
            time.sleep(1)
            current = snapshot(root)
            changed = current != last
            exited = process.poll() is not None

            if changed:
                last = current
                logger.info("Python file change detected. Restarting bot.")
                stop_process(process)
                time.sleep(0.3)
                last = snapshot(root)
                process = subprocess.Popen(cmd, cwd=root)
            elif exited:
                logger.warning(
                    "Bot process exited with code %s. "
                    "Waiting for file changes to restart.",
                    process.returncode,
                )
                while True:
                    time.sleep(1)
                    current = snapshot(root)
                    if current != last:
                        last = current
                        logger.info(
                            "Python file change detected. Restarting bot."
                        )
                        time.sleep(0.3)
                        last = snapshot(root)
                        process = subprocess.Popen(cmd, cwd=root)
                        break
    except KeyboardInterrupt:
        logger.info("Stopping reload watcher.")
        stop_process(process)
