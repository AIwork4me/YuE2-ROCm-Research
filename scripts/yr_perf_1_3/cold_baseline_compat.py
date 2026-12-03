"""Run the frozen baseline runner on the Python 3.10 WSL distribution."""

import hashlib

from scripts.yr_perf_1_0 import cold_baseline


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for buffer in iter(lambda: source.read(1024 * 1024), b""):
            result.update(buffer)
    return result.hexdigest()


if __name__ == "__main__":
    if not hasattr(hashlib, "file_digest"):
        cold_baseline.digest = digest
    raise SystemExit(cold_baseline.main())
