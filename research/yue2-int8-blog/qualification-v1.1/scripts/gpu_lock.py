"""Minimal flock-based GPU ownership context manager for Q3O runners."""
from __future__ import annotations
import contextlib, fcntl, os, time
from pathlib import Path

@contextlib.contextmanager
def gpu_ownership(name: str, wait_s: float = 0.0):
    path = Path(os.environ.get("YUE2_GPU_LOCK", "gpu_shared.lock"))
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("w")
    deadline = time.time() + wait_s
    while True:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.time() >= deadline:
                fh.close()
                raise TimeoutError(f"GPU lock {path} busy for {name}")
            time.sleep(1.0)
    try:
        fh.write(f"{name} {os.getpid()}\n"); fh.flush()
        yield path
    finally:
        try: fcntl.flock(fh, fcntl.LOCK_UN)
        finally: fh.close()
