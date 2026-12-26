#!/usr/bin/env python3
"""Create filtered manifests (probe or subset) from the frozen v15 VAE manifest."""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--manifest", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--ids", nargs="*", default=None)
ap.add_argument("--kinds", nargs="*", default=None)
a = ap.parse_args()
rows = [json.loads(l) for l in a.manifest.read_text().splitlines() if l.strip()]
if a.ids:
    sel = [r for r in rows if r["id"] in set(a.ids)]
elif a.kinds:
    sel = [r for r in rows if r["kind"] in set(a.kinds)]
else:
    sel = rows
a.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in sel))
print(json.dumps([r["id"] for r in sel]))