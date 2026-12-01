"""LoRA fine-tune of Gemma-4-E4B-it on interpretation rows with page crops. Loss on the reply only.

Each row is one passage: the app's system text, a user turn with its crop images and the user text
(rnmath.prompt), and the teacher's narration as the assistant reply. The images are part of every
row's input; the LoRA sits on the text decoder only, so the vision tower and the stock mmproj stay
as they are. A row may also carry the app's repair turn (first reply + repair request, the loss on
the repaired reply only) and a thinking note (Gemma 4 thinking channel, enable_thinking on).

Rows are encoded on demand (RowDataset). make_collate batches rows: per-token tensors are padded on
the right, image tensors stacked in row order. Batch size comes from the config.

Loss mask: the prompt is rendered with the chat template and tokenised with the same images. The
reply tokens are everything after the prompt's length. The prefix check fails loudly if the
template or processor does not give the prompt as a prefix of the full conversation.

Run (rounds 1-3 trained with train_unsloth.py, which shares this file's data path):
    .venv/bin/python train/train_vlm.py --config config/train.toml --prepare-only
    .venv/bin/python train/train_vlm.py --config config/train.toml
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rnmath import prompt  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def conversation(record: dict, images: list, with_reply: bool) -> list[dict]:
    """HF chat format: image placeholders in the user turn, the images are passed to the processor.

    A record with `repair_turn` set is the app's repair exchange: the teacher's refused first answer
    (as the app cleaned it), then the app's RepairRequest for the problems its validator found, then
    the repaired answer as the reply. Only the final reply carries loss (everything before it is the
    prompt), so the refused first answer is context, never a target.

    A record with `thinking_note` (scripts/summarise_traces.py) puts that note in the reply's thinking
    channel; it is rendered with thinking enabled (see encode), and the note carries loss too, so
    the model learns to write it before the answer."""
    user_content = [{"type": "image"} for _ in images]
    user_content.append({"type": "text", "text": prompt.build_user_text_from_record(record)})
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": prompt.SYSTEM}]},
        {"role": "user", "content": user_content},
    ]
    if record.get("repair_turn"):
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": record["first_reply"]}]})
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": prompt.repair_request(record["first_problems"])}]})
    if with_reply:
        reply = {"role": "assistant", "content": [{"type": "text", "text": record["target"]}]}
        if record.get("thinking_note"):
            reply["reasoning"] = record["thinking_note"]
        msgs.append(reply)
    return msgs


def encode(processor, record: dict, data_dir: Path, max_len: int) -> dict | None:
    from PIL import Image

    images = [Image.open(data_dir / rel).convert("RGB") for rel in record.get("images", [])]
    if not images:
        return None
    think = bool(record.get("thinking_note"))  # thinking mode on only for rows that carry a note
    prompt_text = processor.apply_chat_template(conversation(record, images, False),
                                                add_generation_prompt=True, tokenize=False,
                                                enable_thinking=think)
    full_text = processor.apply_chat_template(conversation(record, images, True), tokenize=False,
                                              enable_thinking=think)
    if not full_text.startswith(prompt_text):
        # Gemma-4-26B-A4B's template (2026-07) ends the generation prompt of a thinking-off turn with
        # an empty thought channel, which it leaves out when it renders the assistant turn itself.
        # The server renders the prompt with it, so the reply is trained after it (E4B's template
        # does not do this and never gets here).
        stub = "<|channel>thought\n<channel|>"
        head = prompt_text.removesuffix(stub)
        if not (prompt_text.endswith(stub) and full_text.startswith(head)):
            raise RuntimeError(f"{record['id']}: the chat template does not render the prompt as a prefix")
        full_text = prompt_text + full_text[len(head):]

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


def load_rows(processor, path: Path, max_len: int, label: str, sample: int | None = None,
              seed: int = 0) -> list[tuple[dict, Path]]:
    """Rows that fit max_seq_length, as (record, image dir). Each is encoded once here to check
    its length and loss mask, then thrown away: tensors for every row would not fit in memory.
    Training encodes them again, one at a time, through RowDataset. `sample` (smoke runs only)
    keeps a seeded random subset before checking."""
    if not (ROOT / path).exists():
        print(f"{label}: no file at {path}; skipped")
        return []
    base = (ROOT / path).parent
    rows = read_jsonl(ROOT / path)
    if sample:
        rows = random.Random(seed).sample(rows, min(sample, len(rows)))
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


def prepare(processor, cfg: dict) -> tuple[list, list]:
    """Train and eval rows, checked; prints the first example's loss-carrying tokens."""
    max_len = cfg["model"]["max_seq_length"]
    d = cfg["data"]
    train_rows = load_rows(processor, Path(d["train_path"]), max_len, "train", d.get("sample"),
                           cfg["train"]["seed"])
    eval_rows = load_rows(processor, Path(d["eval_path"]), max_len, "eval", d.get("sample"),
                          cfg["train"]["seed"])
    if not train_rows:
        sys.exit("no usable training rows: run scripts/teacher.py generate first")
    ex = encode(processor, train_rows[0][0], train_rows[0][1], max_len)
    idx = (ex["labels"][0] != -100).nonzero().flatten()
    print("--- first example: tokens with loss (should be the narration only) ---")
    print(repr(processor.tokenizer.decode(ex["input_ids"][0][idx[0]:]))[:300])
    return train_rows, eval_rows


def row_dataset(processor, rows: list[tuple[dict, Path]], max_len: int):
    """A torch Dataset that encodes a row when the trainer asks, so only the current example's
    image tensors are in memory."""
    import torch

    class RowDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, i: int) -> dict:
            record, base = rows[i]
            ex = encode(processor, record, base, max_len)
            if ex is None:  # checked in load_rows(); cannot change unless the files change mid-run
                raise RuntimeError(f"{record['id']}: no longer encodes within max_seq_length")
            return ex

    return RowDataset()


def collate_one(features: list[dict]) -> dict:
    """Batch size 1: the example is already a dict of tensors with batch dimension 1."""
    return dict(features[0])


# Per-token tensors padded on the right with these values; image tensors are stacked instead.
_PAD = {"input_ids": None, "attention_mask": 0, "mm_token_type_ids": 0, "labels": -100}
_STACK = ("pixel_values", "image_position_ids")


def make_collate(pad_token_id: int):
    """A collator for batches of encoded rows (batch size > 1).

    Text tensors are right-padded to the longest row (labels with -100, so padding carries no
    loss; attention 0, so it is never attended). Each image is a fixed block of patches, so the
    batch's images are stacked in row order: the model fills its image tokens in that order.
    """
    import torch
    import torch.nn.functional as F

    def collate(features: list[dict]) -> dict:
        if len(features) == 1:
            return dict(features[0])
        n = max(f["input_ids"].shape[1] for f in features)
        out = {}
        for k, fill in _PAD.items():
            v = pad_token_id if fill is None else fill
            out[k] = torch.cat([F.pad(f[k], (0, n - f[k].shape[1]), value=v) for f in features])
        for k in _STACK:
            out[k] = torch.cat([f[k] for f in features])
        unknown = set(features[0]) - set(_PAD) - set(_STACK)
        if unknown:
            raise RuntimeError(f"collate does not know how to batch {sorted(unknown)}")
        return out

    return collate


def training_args(cfg: dict, has_eval: bool, gradient_checkpointing: bool):
    from transformers import TrainingArguments

    t = cfg["train"]
    return TrainingArguments(
        output_dir=str(ROOT / t["output_dir"]),
        num_train_epochs=t["num_train_epochs"],
        max_steps=t.get("max_steps", -1),  # a smoke config sets a handful; -1 trains by epochs
        per_device_train_batch_size=t.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=t["learning_rate"], lr_scheduler_type=t["lr_scheduler_type"],
        # transformers 5.x removed warmup_ratio; a float in [0, 1) as warmup_steps is a ratio.
        warmup_steps=float(t["warmup_ratio"]), weight_decay=t["weight_decay"], optim=t["optim"],
        bf16=t["bf16"], gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # as cavegemma-e4b, on this box
        logging_steps=t["logging_steps"], save_strategy="steps", save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"], eval_strategy="epoch" if has_eval else "no",
        report_to="none", seed=t["seed"], remove_unused_columns=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/train.toml")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(ROOT / cfg["model"]["base"])
    max_len = cfg["model"]["max_seq_length"]
    train_rows, eval_rows = prepare(processor, cfg)
    if args.prepare_only:
        return

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, Trainer

    lcfg = cfg["lora"]
    model = AutoModelForImageTextToText.from_pretrained(
        ROOT / cfg["model"]["base"], dtype=torch.bfloat16, attn_implementation=cfg["model"]["attn_implementation"])
    model.config.use_cache = False  # incompatible with gradient checkpointing
    model = get_peft_model(model, LoraConfig(
        r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"], bias="none",
        target_modules=lcfg["target_modules_regex"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    t = cfg["train"]
    # The trainer's sampler shuffles each epoch, seeded by `seed`.
    trainer = Trainer(model=model, args=training_args(cfg, bool(eval_rows), t["gradient_checkpointing"]),
                      train_dataset=row_dataset(processor, train_rows, max_len),
                      eval_dataset=row_dataset(processor, eval_rows, max_len) if eval_rows else None,
                      data_collator=collate_one)
    resume = any((ROOT / t["output_dir"]).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume)
    model.save_pretrained(ROOT / t["output_dir"] / "final")
    print(f"adapter saved to {t['output_dir']}/final (prompt {prompt.VERSION})")


if __name__ == "__main__":
    main()
