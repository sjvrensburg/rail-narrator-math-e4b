"""The same LoRA fine-tune as train_vlm.py, with Unsloth loading the model and doing checkpointing.

Only the model side differs. Rows, encoding, loss mask, on-demand dataset and TrainingArguments
come from train_vlm.py, so a run here is comparable to a plain-peft run step for step. The LoRA
must land on exactly the modules train_vlm.py's regex selects (text decoder q/k/v/o and
gate/up/down); the script refuses to train otherwise, and refuses LoRA in the vision tower.

Venv: ~/venvs/unsloth-probe (Unsloth 2026.10.3 on the shared ROCm torch; recipe in
~/Projects/unsloth-probe/RECIPE.sh). Unsloth must be imported before transformers.

    ~/venvs/unsloth-probe/bin/python train/train_unsloth.py --config config/train-smoke-unsloth.toml
    ~/venvs/unsloth-probe/bin/python train/train_unsloth.py --config config/train.toml
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tomllib
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import unsloth  # noqa: E402, F401  (patches transformers; must come first)
from unsloth import FastModel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_vlm  # noqa: E402

# train_vlm.py's peft run on the same regex for Gemma-4-E4B (2026-11-29 smoke). Another base sets
# [lora] expected_trainable in its config (0: do not check, the run prints the count).
EXPECTED_TRAINABLE = 34_881_536


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/train.toml")
    args = ap.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))

    import torch
    from transformers import AutoProcessor, Trainer

    if not torch.cuda.is_available():
        sys.exit("torch.cuda.is_available() is False: wrong venv? (~/venvs/unsloth-probe)")
    base = ROOT / cfg["model"]["base"]
    max_len = cfg["model"]["max_seq_length"]
    # Our own processor encodes the rows, exactly as in train_vlm.py.
    processor = AutoProcessor.from_pretrained(base)
    train_rows, eval_rows = train_vlm.prepare(processor, cfg)

    model, _ = FastModel.from_pretrained(
        model_name=str(base), max_seq_length=max_len, dtype=torch.bfloat16, load_in_4bit=False,
        full_finetuning=False, device_map={"": 0})
    off = sorted({str(p.device) for p in model.parameters()} - {"cuda:0"})
    if off:
        sys.exit(f"parameters on {off} after load: refusing to train with a split model")

    lc, t = cfg["lora"], cfg["train"]
    model = FastModel.get_peft_model(
        model, r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], bias="none",
        target_modules=lc["target_modules_regex"],
        finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        use_gradient_checkpointing="unsloth" if t["gradient_checkpointing"] else False,
        random_state=t["seed"], max_seq_length=max_len)

    trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    total = sum(k for _, k in trainable)
    pattern = re.compile(lc["target_modules_regex"])
    # A MoE base may also train its fused expert tensors (Unsloth does when MLP modules are on): a
    # config says so with [lora] extra_allowed_regex. Anything else outside the regex is refused.
    extra = re.compile(lc["extra_allowed_regex"]) if lc.get("extra_allowed_regex") else None
    stray = [n for n, _ in trainable if not pattern.search(n) and not (extra and extra.search(n))]
    print(f"trainable {total:,} params in {len(trainable)} tensors")
    if stray:
        sys.exit(f"LoRA outside the target regex (e.g. {stray[:3]}): refusing")
    expected = lc.get("expected_trainable", EXPECTED_TRAINABLE)
    if expected and total != expected:
        sys.exit(f"trainable {total:,} != {expected:,} from the peft run: refusing")

    init = cfg["model"].get("init_adapter")
    if init:
        # Continue from an earlier adapter: same modules, so every saved tensor must load, and no
        # LoRA B may stay at its zero initialisation.
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        saved = load_file(str(ROOT / init / "adapter_model.safetensors"))
        res = set_peft_model_state_dict(model, saved)
        if res.unexpected_keys:
            sys.exit(f"{init}: {len(res.unexpected_keys)} saved tensors did not load, e.g. "
                     f"{res.unexpected_keys[:3]}: refusing")
        zero_b = [n for n, p in model.named_parameters() if "lora_B" in n and not p.any()]
        if zero_b:
            sys.exit(f"{init}: {len(zero_b)} LoRA B tensors still zero after loading: refusing")
        print(f"initialised from {init}: {len(saved)} tensors")

    trainer = Trainer(model=model, args=train_vlm.training_args(cfg, bool(eval_rows), False),
                      train_dataset=train_vlm.row_dataset(processor, train_rows, max_len),
                      eval_dataset=(train_vlm.row_dataset(processor, eval_rows, max_len)
                                    if eval_rows else None),
                      data_collator=train_vlm.make_collate(processor.tokenizer.pad_token_id))
    resume = any((ROOT / t["output_dir"]).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume)
    print(f"peak memory allocated {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
          f"reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
    model.save_pretrained(ROOT / t["output_dir"] / "final")
    print(f"adapter saved to {t['output_dir']}/final (prompt {train_vlm.prompt.VERSION})")


if __name__ == "__main__":
    main()
