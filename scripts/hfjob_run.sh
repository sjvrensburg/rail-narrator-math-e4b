#!/usr/bin/env bash
# HF Jobs entry point (bundled as run.sh by scripts/make_hf_bundle.sh): install, fetch the pinned
# base, train each config in $CONFIG (space separated), and push each adapter to $OUT_REPO
# (private; a config's output dir name is appended when there are several). OUT_REPO empty: no push.
# Env: BUNDLE (dataset repo with the bundle), CONFIG, OUT_REPO; BASE_REPO / BASE_REV (default: Gemma-4-E4B-it, pinned).
set -euo pipefail
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_MININTERVAL=60 TRANSFORMERS_VERBOSITY=warning PIP_PROGRESS_BAR=off
nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q --no-cache-dir "unsloth==2026.10.3" "unsloth_zoo==2026.11.13" "transformers==5.17.0" "peft==0.21.0" \
  "accelerate==1.15.0" "trl==1.13.0" pillow "huggingface_hub>=1.0"
mkdir -p /work && cd /work
# One archive for the images and the rows (thousands of single files download slowly).
hf download "$BUNDLE" --repo-type dataset --local-dir /work --exclude "data/*"
tar -xf /work/data.tar -C /work
BASE_REPO=${BASE_REPO:-google/gemma-4-E4B-it}; BASE_REV=${BASE_REV:-ee0ef6023621cff504d758262d4e04895a5af4a2}
hf download "$BASE_REPO" --revision "$BASE_REV" --local-dir "artifacts/base/$(basename "$BASE_REPO")"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))'
read -ra configs <<< "$CONFIG"
for cfg in "${configs[@]}"; do
  echo "=== $cfg"
  python train/train_unsloth.py --config "$cfg" 2>&1 | tee "train-$(basename "$cfg" .toml).log"
  out=$(python -c "import tomllib; print(tomllib.load(open('$cfg','rb'))['train']['output_dir'])")
  cp "train-$(basename "$cfg" .toml).log" "$out/final/train.log"
  rm -f "$out/final/README.md"   # peft's card names the base by local path, which the Hub refuses
  if [ -n "${OUT_REPO:-}" ]; then
    repo=$OUT_REPO; [ ${#configs[@]} -gt 1 ] && repo="$OUT_REPO-$(basename "$out")"
    hf repos create "$repo" --private --exist-ok
    hf upload "$repo" "$out/final" . --commit-message "adapter from $cfg"
    echo "DONE: adapter pushed to $repo"
  fi
done
echo "ALL DONE"
