#!/usr/bin/env python3
"""Audit wrapper entrypoint: installs hooks via yue2_audit_hooks/sitecustomize."""
import os, sys
try:
    import yue2_audit_hooks as h
    h.install()
except Exception:
    pass
from sglang.cli.main import main
if __name__ == "__main__":
    sys.argv[0] = "sglang"
    main()
