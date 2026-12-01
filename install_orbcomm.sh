#!/usr/bin/env bash
# Place this file and orbcomm_pipeline_outputs.zip in the satnav repo root, then run:
#   bash install_orbcomm.sh [path/to/orbcomm_pipeline_outputs.zip]
# Existing files are never overwritten. Needs only Python (already required by the project).
set -euo pipefail

ZIP="${1:-orbcomm_pipeline_outputs.zip}"
[ -f "$ZIP" ] || { echo "Zip not found: $ZIP"; exit 1; }
{ [ -d src/satnav ] && [ -d scripts ] && [ -d docs ]; } || {
  echo "Run this from the satnav repo root (src/satnav, scripts, docs not found here)."; exit 1; }

PY=$(command -v python3 || command -v python || true)
[ -n "$PY" ] || { echo "Python not found."; exit 1; }

"$PY" - "$ZIP" <<'PYEOF'
import sys, zipfile, os
added, skipped = [], []
with zipfile.ZipFile(sys.argv[1]) as z:
    for info in z.infolist():
        name = info.filename
        if name.endswith("/"):
            continue
        if name.startswith("/") or ".." in name.split("/"):
            sys.exit(f"Unsafe path in zip: {name}")
        if os.path.exists(name):
            skipped.append(name); continue
        os.makedirs(os.path.dirname(name), exist_ok=True)
        with z.open(info) as src, open(name, "wb") as dst:
            dst.write(src.read())
        added.append(name)
print(f"Added {len(added)} files, skipped {len(skipped)} that already exist.")
for s in skipped[:10]:
    print("  kept existing:", s)
PYEOF

chmod +x scripts/run_orbcomm_pipeline.sh 2>/dev/null || true
echo "Done. Check with:  git status"
echo "Optional re-run:   bash scripts/run_orbcomm_pipeline.sh"
