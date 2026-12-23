#!/usr/bin/env python3
"""Console-entry wrapper for a source checkout of SGLang (spawn-safe)."""
import sys
from sglang.cli.main import main

if __name__ == "__main__":
    sys.argv[0] = "sglang"
    main()
