# Exploring Qwen4-35B-A3B as a future base (2026-12-10)

Status: desk research and one cheap probe. Nothing trained, nothing spent. The contract stays `math-interpret/8`; the request builder, teacher,
validator and gate are unchanged. This note says what would change and what to check first.

## What the model is (from the Hub card and `config.json`, `Qwen/Qwen4-35B-A3B`, Apache-2.0)

- `Qwen4MoeForConditionalGeneration`, `image-text-to-text`; a 27-layer vision tower (hidden 1152, out 2048) feeds the text model. Post-trained
  checkpoint only: no base model repo is public (the `-Base` and `-Instruct` ids answer 401).
- Text model: 40 layers = 10 x (3 x Gated DeltaNet + 1 x sparse attention), each followed by an MoE (256 experts, 8 per token, expert width 512, one
  shared expert), hidden size 2048, 16 heads, 2 KV heads, hyper-connections (`hc_count` 4), MTP head (1 layer), context 1,048,576.
- 35B total / 3B active, **plus a 20B n-gram embedding table ("engram", 10M entries at layer 2) and 2B MTP**. BF16 checkpoint: 113.6 GB, 33 shards.
- Thinking is controlled by `reasoning_effort` (`off`/`low`/default) or `enable_thinking=False`. Sampling advice: non-thinking temperature 0.7,
  top_p 0.8, top_k 20, presence_penalty 1.5. `gate.py` already sends `enable_thinking: false`.

## What differs from the Gemma runs

| | Gemma-4-26B-A4B (round 6) | Qwen4-35B-A3B |
|---|---|---|
| layout | standard attention + fused-expert MoE | linear attention hybrid, hyper-connections, fused experts, engram |
| weights to hold in training | 52 GB BF16 | 113.6 GB BF16, of which ~40 GB is the (frozen) engram |
| trainer | Unsloth + our fused-expert LoRA + `merge_lora.py` | Unsloth documents an **attention-only** LoRA (experts, vision, engram frozen), text-only recipe, 1,024 tokens, batch 1 |
| images in training rows | yes (crops go through the stock vision tower) | not covered by Unsloth's recipe: must be tested |
| HF Jobs flavour that fits | h200 (141 GB), ~$30-35 | h200x2 (282 GB, $10/h) likely; one h200 is too tight with the engram resident |
| local serving | Q4_K_M 16.8 GB on this box | resident `qwen4-35b-a3b` service (IQ3_S GSQ-RCO quant); Q6_K 51 GB and mmproj BF16 in `~/models/qwen4-35b-a3b/` |
| llama.cpp | fine | the halobox build runs it, with `--spec-type draft-mtp` |

Consequences for the recipe:
1. `transformers` here is 5.17.0 (pinned); 5.27.0 is current. Whether 5.17 knows `qwen4_moe` is unchecked; HF Jobs would need a newer pin, and
   the unsloth_zoo pin (2026.11.13) was needed for Gemma-4, so Qwen4 needs its own pin pair. First action on the Jobs side: a 10-minute CPU
   smoke job that loads the config and tokenizer and runs one training-style forward on a few layers.
2. Attention-only LoRA gives far fewer trainable parameters than the 26B's 494M (which includes the fused experts). It may be enough: the task is a
   style-and-faithfulness shift. But the 26B result so far says capacity in the experts mattered less than size; this is the unknown to test.
3. Rendering: use Qwen's own chat template and `encoding_qwen4.py` for the prompt/reply mask; calibration text for the imatrix must be rendered with
   the Qwen4 template (the lesson from the Gemma-26B's empty thought channel). The loss mask check in `train_vlm.py` (prompt is a token prefix of
   the full conversation) will tell if the template inserts a thinking block in the generation prompt.
4. Images: our contract sends crop images before the text. Qwen4's vision path uses patch 16, merge 2, `min_pixels` guidance in the card. The
   crops were sized for Gemma; check token counts per crop and that nothing is silently downscaled.
5. Quantisation: Q4_K_M with an imatrix needs the Qwen4 GGUF converter and an imatrix computed from a Q8_0 (as for the 26B); the engram table
   makes the file larger than 35B suggests (Q6_K is 51 GB). The resident IQ3_S file is a custom quant, not a comparison point for quality.
6. Serving: it must coexist with the resident assistant service (same weights family), so a tuned Qwen4 either replaces it in the unit or runs
   under a second alias after `takedown_servers.sh`.

## Why it might be worth it

The Gemma-4-26B-A4B tuned for `/8` is already level with DeepSeek on wrong readings (4% v 3%, p = 0.45). Qwen4-35B-A3B only pays if it (a) matches
that at a lower memory cost or (b) is more faithful on dense display equations, where the remaining 26B errors are. The first check is the
stock model's gate and meaning numbers, which cost no training.

## Order of work (each step needs no teacher spend)

1. **Stock probe** (first part done, see Result): gate the stock model on the 300 meaning passages with thinking off. The resident IQ3_S server is only a
   rough guide; the real baseline is the Q6_K file, served alone (needs the resident service down: operator's go-ahead).
2. **Blind meaning check**: stock Qwen4 beside the tuned 26B, E4B round 6 and DeepSeek, with `eval/meaning_judge_v8.md`, in one run.
3. **Load test on HF Jobs (cpu or one GPU, minutes)**: config, tokenizer, a forward on an image row; list the module names LoRA can target;
   measure memory on h200x2 for 3,072 tokens, batch 1.
4. **Mask test locally**: tokenise with the Qwen4 template (`train_vlm.py --prepare-only` equivalent) on the existing `targets-round6.jsonl`
   rows and confirm the reply mask. The targets themselves need no change: they are the teacher's answers to the same request.
5. Only then ask for a training run: attention LoRA on the round 6 set (30,495 rows), estimated on h200x2 at several hours; cost to be estimated
   from step 3's timing before approval.

## Open questions

- Does the attention-only LoRA recipe work with image inputs, or does it need the vision-language data path (Unsloth documents text-only)?
- Is the engram needed in memory for training at all (Unsloth moves it to SSD for inference)? If it can stay on disk, one h200 may suffice.
- Does the model think by default in the llama.cpp server for our requests? The gate forces `enable_thinking: false`; the thinking-off answers must
  stay the shipped mode, as with the Gemma models.
- Is a base (non-post-trained) checkpoint available? Without one, tuning starts from an agentic post-train; our Gemma models also started from
  the instruction model, so this is the same situation, but the style prior may be farther from `/8`.

## Result: stock probe (2026-12-10)

First 100 of the 300 meaning ids, resident server (IQ3_S quant, thinking off, `gate.py`, `/8` validator): first answer passes 89.0%, the app would
speak 99.0% (11 repair turns; 8 of the 11 first-answer failures were "too long to speak", 2 symbols). Median 44 tokens, no thinking words.
For scale, on all 300: stock E4B 82.3% / 96.3%, stock 26B 91.0% / 98.0%, tuned 26B 98.3% / 99.7%. A 100-passage subset and a 3-bit quant make
this a rough guide only, but the stock model is already in the 26B's range on form, and its main form failure is length, which tuning fixes.
Meaning is not measured yet.
