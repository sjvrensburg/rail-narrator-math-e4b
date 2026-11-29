"""LoRA fine-tune of Gemma-4-E4B-it on interpretation rows with page crops. Loss on the reply only.

Each row is one passage: the app's system text, a user turn with its crop images and the user text
(rnmath.prompt), and the teacher's narration as the assistant reply. Batch size 1, with gradient
accumulation, so no padding and no image-batch collation.

Loss mask: the prompt is rendered with the chat template and tokenised with the same images. The
reply tokens are everything after the prompt's length. The prefix check fails loudly if the
template or processor does not give the prompt as a prefix of the full conversation.

Run:
    .venv/bin/python train/train_vlm.py --config config/train.toml --prepare-only
    .venv/bin/python train/train_vlm.py --config config/train.toml

NOT RUN. The multimodal path (processor, image tokens, Gemma 4 chat template with images) is
written from the transformers API, not yet executed on this box. Run --prepare-only first and
read the printed mask before any training.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rnmath import prompt  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def conversation(record: dict, images: list, with_reply: bool) -> list[dict]:
    """HF chat format: image placeholders in the user turn, the images are passed to the processor."""
    user_content = [{"type": "image"} for _ in images]
    user_content.append({"type": "text", "text": prompt.build_user_text_from_record(record)})
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": prompt.SYSTEM}]},
        {"role": "user", "content": user_content},
    ]
    if with_reply:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": record["target"]}]})
    return msgs


def encode(processor, record: dict, data_dir: Path, max_len: int) -> dict | None:
    from PIL import Image

    images = [Image.open(data_dir / rel).convert("RGB") for rel in record.get("images", [])]
    if not images:
        return None
    prompt_text = processor.apply_chat_template(conversation(record, images, False),
                                                add_generation_prompt=True, tokenize=False)
    full_text = processor.apply_chat_template(conversation(record, images, True), tokenize=False)
    if not full_text.startswith(prompt_text):
        raise RuntimeError(f"{record['id']}: the chat template does not render the prompt as a prefix")

    p = processor(text=prompt_text, images=images, return_tensors="pt")
    f = processor(text=full_text, images=images, return_tensors="pt")
    n = p["input_ids"].shape[1]
    if f["input_ids"].shape[1] > max_len:
        return None  # dropped, never truncated
    if not (f["input_ids"][0, :n] == p["input_ids"][0]).all():
        raise RuntimeError(f"{record['id']}: prompt tokens are not a prefix of the full tokens")
    labels = f["input_ids"].clone()
    labels[:, :n] = -100
    return {**{k: v for k, v in f.items()}, "labels": labels}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/train.toml")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(ROOT / cfg["model"]["base"])
    max_len = cfg["model"]["max_seq_length"]

    def build(path: Path, label: str) -> list[tuple[dict, Path]]:
        """Rows that fit max_seq_length, as (record, image dir). Each is encoded once here to check
        its length and loss mask, then thrown away: tensors for every row would not fit in memory.
        Training encodes them again, one at a time, through RowDataset."""
        if not (ROOT / path).exists():
            print(f"{label}: no file at {path}; skipped")
            return []
        base = (ROOT / path).parent
        rows = read_jsonl(ROOT / path)
        kept, lengths, reply_lengths = [], [], []
        for i, r in enumerate(rows):
            ex = encode(processor, r, base, max_len)
            if ex is not None:
                kept.append((r, base))
                lengths.append(ex["input_ids"].shape[1])
                reply_lengths.append(int((ex["labels"] != -100).sum()))
            if (i + 1) % 1000 == 0:
                print(f"  {label}: {i + 1}/{len(rows)}", flush=True)
        print(f"{label}: kept {len(kept)} / {len(rows)} (max_seq_length {max_len})")
        if lengths:
            q = sorted(lengths)
            pct = {p: q[min(len(q) - 1, int(p / 100 * len(q)))] for p in (50, 90, 99)}
            print(f"  tokens per example: p50 {pct[50]}, p90 {pct[90]}, p99 {pct[99]}, max {q[-1]}; "
                  f"reply tokens: mean {sum(reply_lengths) / len(reply_lengths):.0f}, "
                  f"max {max(reply_lengths)}")
        return kept

    train_rows = build(Path(cfg["data"]["train_path"]), "train")
    eval_rows = build(Path(cfg["data"]["eval_path"]), "eval")
    if not train_rows:
        sys.exit("no usable training rows: run scripts/teacher.py generate first")

    sample = encode(processor, train_rows[0][0], train_rows[0][1], max_len)
    idx = (sample["labels"][0] != -100).nonzero().flatten()
    print("--- first example: tokens with loss (should be the narration only) ---")
    print(repr(processor.tokenizer.decode(sample["input_ids"][0][idx[0]:]))[:300])

    if args.prepare_only:
        return

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, Trainer, TrainingArguments

    lcfg = cfg["lora"]
    model = AutoModelForImageTextToText.from_pretrained(
        ROOT / cfg["model"]["base"], dtype=torch.bfloat16, attn_implementation=cfg["model"]["attn_implementation"])
    model = get_peft_model(model, LoraConfig(
        r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"], bias="none",
        target_modules=lcfg["target_modules_regex"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    class RowDataset(torch.utils.data.Dataset):
        """Encodes a row when the trainer asks for it, so only the current example is in memory."""
        def __init__(self, rows: list[tuple[dict, Path]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, i: int) -> dict:
            record, base = self.rows[i]
            ex = encode(processor, record, base, max_len)
            if ex is None:  # checked in build(); cannot change unless the files change mid-run
                raise RuntimeError(f"{record['id']}: no longer encodes within max_seq_length")
            return ex

    class Batch:
        """batch size 1: the example is already a dict of tensors with batch dimension 1."""
        def __call__(self, features):
            f = features[0]
            return {k: v for k, v in f.items()}

    t = cfg["train"]
    args_tr = TrainingArguments(
        output_dir=str(ROOT / t["output_dir"]),
        num_train_epochs=t["num_train_epochs"],
        per_device_train_batch_size=1,
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=t["learning_rate"], lr_scheduler_type=t["lr_scheduler_type"],
        warmup_ratio=t["warmup_ratio"], weight_decay=t["weight_decay"], optim=t["optim"],
        bf16=t["bf16"], gradient_checkpointing=t["gradient_checkpointing"],
        logging_steps=t["logging_steps"], save_strategy="steps", save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"], eval_strategy="epoch" if eval_rows else "no",
        report_to="none", seed=t["seed"], remove_unused_columns=False,
    )
    # The trainer's sampler shuffles each epoch, seeded by `seed`.
    trainer = Trainer(model=model, args=args_tr, train_dataset=RowDataset(train_rows),
                      eval_dataset=RowDataset(eval_rows) if eval_rows else None, data_collator=Batch())
    resume = any((ROOT / t["output_dir"]).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume)
    model.save_pretrained(ROOT / t["output_dir"] / "final")
    print(f"adapter saved to {t['output_dir']}/final (prompt {prompt.VERSION})")


if __name__ == "__main__":
    main()
