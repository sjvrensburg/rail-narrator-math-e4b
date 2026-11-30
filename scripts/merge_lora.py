"""Merge a LoRA adapter into Gemma-4-E4B-it and save a plain HF checkpoint.

Called by scripts/merge_and_gguf.sh; usable on its own:
    .venv/bin/python scripts/merge_lora.py --base artifacts/base/gemma-4-E4B-it \
        --adapter artifacts/adapter/final --out artifacts/merged

Copied from cavegemma-e4b/scripts/merge_lora.py (same base, same LoRA target regex). The adapter
may come from train_unsloth.py: it saves a standard peft adapter, which loads here unchanged.

Runs on the CPU on purpose: merging is a one-off ~16 GB bf16 job that needs no GPU, and the
GPU's GTT is shared with the resident llama-server units. Memory is unified on this box, so
"CPU" costs the same RAM, just no GPU queue contention.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Non-weight files the converter and llama-server need, copied verbatim from the base so
# the merged GGUF embeds the same tokenizer and chat template as the stock one.
CARRY = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
         "processor_config.json", "generation_config.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--adapter", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    print(f">>> loading base {args.base} (bf16, cpu)")
    base = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16,
                                                       device_map="cpu")
    n_base = sum(1 for _ in base.state_dict())
    print(f">>> applying adapter {args.adapter}")
    model = PeftModel.from_pretrained(base, args.adapter)
    merged = model.merge_and_unload()

    sd_keys = list(merged.state_dict())
    leftovers = [k for k in sd_keys if "lora_" in k]
    if leftovers or len(sd_keys) != n_base:
        sys.exit(f"merge left LoRA tensors or changed the key set: {leftovers[:5]} "
                 f"({len(sd_keys)} vs {n_base} keys)")

    args.out.mkdir(parents=True, exist_ok=True)
    print(f">>> saving merged checkpoint -> {args.out}")
    merged.save_pretrained(args.out, safe_serialization=True)
    for name in CARRY:
        src = args.base / name
        if src.exists():
            shutil.copy2(src, args.out / name)
    print(">>> done")


if __name__ == "__main__":
    main()
