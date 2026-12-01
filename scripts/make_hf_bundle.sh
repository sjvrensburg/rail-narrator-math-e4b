#!/usr/bin/env bash
# Build an HF Jobs bundle in DIR: run.sh, code, the configs, and data.tar holding the training and
# eval rows with only the images they reference (paths kept relative to each rows file).
#   bash scripts/make_hf_bundle.sh DIR CONFIG...
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=$1; shift
rm -rf "$DIR" && mkdir -p "$DIR/config"
cp scripts/hfjob_run.sh "$DIR/run.sh"
cp -r src train "$DIR/"
find "$DIR" -name __pycache__ -prune -exec rm -rf {} +
cp "$@" "$DIR/config/"
.venv/bin/python - "$DIR" "$@" <<'PY'
import json, os, sys, tarfile, tomllib
out, cfgs = sys.argv[1], sys.argv[2:]
files = set()
for c in cfgs:
    d = tomllib.load(open(c, "rb"))["data"]
    for key in ("train_path", "eval_path"):
        p = d.get(key)
        if not p or not os.path.exists(p):
            continue
        files.add(os.path.normpath(p))
        base = os.path.dirname(p)
        for ln in open(p, encoding="utf-8"):
            for img in json.loads(ln).get("images", []):
                f = os.path.normpath(os.path.join(base, img))
                if not os.path.exists(f):
                    sys.exit(f"missing image {f} (from {p})")
                files.add(f)
with tarfile.open(os.path.join(out, "data.tar"), "w") as t:
    for f in sorted(files):
        t.add(f)
print(f"data.tar: {len(files)} files")
PY
du -sh "$DIR"
