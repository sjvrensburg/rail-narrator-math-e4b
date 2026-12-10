# rail-narrator-math-e4b

A LoRA fine-tune of **Gemma-4-E4B-it** that replaces rail-narrator's frontier-API maths
interpretation (the app's default mode, `MathMode.Interpret`). Input: the page crop of a
passage, its garbled text layer, optional formula-model LaTeX, and the text around it. Output: the
plain sentences a narrator would say in its place. The contract is the app's own prompt
(`math-interpret/8`, `rail-narrator/src/RailNarrator.Inference/MathInterpreter.cs`) and its validator.

## Status (2026-12-10): retrained for `math-interpret/8`

rail-narrator v0.1.18 changed the maths prompt to `math-interpret/8` (a casual listener with the page at hand: leave out counting
subscripts and sum limits, keep a symbol's name once, at most 1.5x a reading of the notation). **Round 6 (E4B, Q4_K_M 5.3 GB) is the
E4B for `/8`**: trained from the base on 30,495 DeepSeek rows (`/8` prompt, same recipe as round 5, 5 h 37 min on an A100). On 3,304 held-out
passages the app's validator passes its first answer 97.2% of the time (the app would speak 99.7%); stock E4B passes 82.3% (96.3%) on the 300
meaning passages. Blind meaning check (298 passages, 4 judges, `eval/meaning_judge_v8.md`):

| | wrong | omits | natural (1-3) | too long | words vs teacher |
|---|---|---|---|---|---|
| stock E4B | 19% | 30% | 2.30 | 6% | 1.04 |
| round 5 (`/7` model) | 6% | 4% | 2.22 | 12% | 1.11 |
| **round 6** | **9%** | 16% | **2.58** | **4%** | 1.00 |
| DeepSeek (teacher) | 4% | 18% | 2.77 | 3% | 1.00 |

Round 6 reads as the new contract asks (as short as the teacher, more natural than round 5) at a small accuracy cost (r5 vs r6 wrong, p = 0.07;
r6 vs DeepSeek p = 0.011): `/8` asks a small model to paraphrase and abbreviate. The 26B-A4B for `/8` is trained: 4% wrong, level with DeepSeek (3%, p = 0.45), 99.7% spoken by the form gate (blind run on 298 passages, `docs/experiment-log.md`). Nothing for `/8` beyond the E4B is
published yet; the public repos still hold the `/7` models. The section below is the `/7` state (2026-12-02).

## Status (2026-12-02, `/7`)

**Round 5 is the model to ship: Q4_K_M, thinking off.** Trained from the base on 30,479 teacher rows
(DeepSeek) under the `/7` contract. Numbers are on 300 held-out passages from documents the training
never saw, judged blind by Claude reviewers (accuracy, naturalness, verbosity); only comparisons inside
one run are reliable (the same answers move 3-4 points between judge runs).

| | wrong | omits | pads | natural (1-3) | size |
|---|---|---|---|---|---|
| stock Gemma-4-E4B-it | 22-27% | 19-26% | 20-25% | 2.1-2.2 | 8.0 GB (Q8) |
| round 2 (the `/6` model) | 9-15% | 10-13% | 10-13% | 2.5 | 8.0 GB |
| **round 5, Q4_K_M** (Q8_0: 8-9% wrong) | **10%** | **3%** | **2%** | **2.5** | **5.3 GB** |
| DeepSeek (the teacher) | 2-4% | 2-8% | 3-7% | 2.5-2.6 | API |
| stock Gemma-4-26B-A4B (untuned) | 8% | 5% | 8% | 2.4 | 26.9 GB (Q8) |

The form gate (the app's validator plus the prompt rules, 3,304 eval passages) no longer separates the
models: stock passes 97.7%, round 2 99.8%, round 5 99.9%. Thinking on (trained, 13,077 noted rows) gives no
gain in meaning (14 vs 14 wrong, p = 1.0) and costs 2.3x the tokens, so it ships off.
Round 5's remaining errors are notation conventions (`B_2` read as "B squared", the weak-convergence arrow,
`∨`), long-expression structure and a few inventions; DeepSeek reads the same inputs at 2-4% wrong, so the
inputs suffice. The size probe (stock 26B-A4B beats tuned E4B round 2) says model size is part of what is
left. The 26B (3% wrong) and E2B (11-12%) were fine-tuned too; see the size table below.

The full record of what was run, with costs and the negative results, is `docs/experiment-log.md`.
Why `/7` matters: rail-narrator#109 showed the app's "mostly reads notation" repair made notation-dense
answers less accurate (omissions 0-1% -> 36-45% after the repair); the fix (passage-relative notation share,
formula-aware length cap, first answer kept when no repair is accepted) moved the contract, so the data,
the gate and the targets were rebuilt (`docs/plan-after-109.md`).

### Size range (all tuned from the same recipe; blind meaning check, 300 held-out passages)

| model | stock wrong | tuned wrong | tuned Q4_K_M |
|---|---|---|---|
| Gemma-4-E2B | 41% | 11-12% | 3.4 GB (13%) |
| Gemma-4-E4B | 22-27% | 8-10% | 5.3 GB (10%) |
| Gemma-4-26B-A4B | 8% | 3% | 16.8 GB (3%, level with DeepSeek) |

Q4_K_M (importance matrix on training conversations) loses nothing measurable at any size. Pick by memory: E2B 3.4 GB, E4B 5.3 GB, 26B 16.8 GB.
MTP speculative decoding gives 1.2-1.5x for one stream, nothing at 4+ concurrent requests. Running the whole narrator locally (layout, OCR,
TTS plus this model) may be out of reach for many users. Details: `docs/experiment-log.md`.

## Pipeline (what was run)

```
rail-narrator/tools/RailNarrator.InterpretExport  (pinned build in artifacts/app-tool, SOURCE.txt)
   │  export --corpus config/corpus.jsonl --pdf-dir data/corpus/pdf --out data/out/corpus-v7
   │  (the app's planner and crops; 250 arXiv papers, CC licences, split by document: 220 train / 30 eval)
   ▼
scripts/teacher.py generate-corpus      DeepSeek (thinking high, teacher-only guidance), the app's one repair turn;
   │                                    scripts/rejudge.py + seed_teacher_logs.py reuse answers across validators
   ▼
scripts/teacher.py refilter + merge     the target is what the app speaks (rnmath.app_check.spoken_after_repair):
   │                                    an accepted answer, else a first answer refused for style alone
   ▼
scripts/make_round5_set.py              first answers (with thinking notes where made for exactly that answer, else
   │                                    plain) + repair exchanges only for targets that are repairs
   ▼
scripts/make_hf_bundle.sh + scripts/hfjob_run.sh     HF Jobs, A100 80 GB, Unsloth, batch 2 x 8, 1 epoch (~4.5 h, ~$11)
   ▼
scripts/merge_and_gguf.sh               merge, BF16 GGUF, Q8_0; scripts/quant_r5.sh: importance matrix + Q4_K_M
   ▼
eval/gate.py (scripts/gate_r5_v7.sh)    the app's validator on every eval passage, one llama-server at a time
eval/meaning_check.py                   blind meaning check: ids, prepare, 4 judge agents, aggregate (paired sign tests)
```

## Running it

```bash
# Tests (prompt sync against MathInterpreter.cs: check it ran, not skipped).
RAIL_NARRATOR_SRC=../rail-narrator .venv/bin/python -m pytest

# Export, gate, meaning check: see CLAUDE.md "Commands" and the scripts above. Paid steps need the
# operator's approval (the DeepSeek balance is final); the key is never put in the shell:
~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/teacher.py probe <passages.jsonl>
```

## Decisions

- **Teacher: DeepSeek `deepseek-flash`.** Chosen by the operator. Its Terms of Use (4.2(3), as fetched) permit
  training other models on outputs; the copy and date go with the data.
- **Requests match the app.** Teacher, student and gate share one request builder (`scripts/teacher.py::_messages`);
  only the teacher gets extra guidance (`config/teacher-guidance/`), and no guidance reaches the student.
- **The app's validator is the filter and the metric** (`rnmath.app_check`, the pinned `check` tool), plus the
  prompt rules the app does not test (`rnmath.speech_check`) and a symbol filter for repairs (`rnmath.symbols`).
- **Split by document; licensed corpus only** (arXiv, pre-2023, CC0 / CC BY / CC BY-SA).
- **No hand-written rows.** Targets come only from the teacher.
- **Training on HF Jobs**, the local box only serves and judges (the LoRA is text-decoder only, so the stock
  `mmproj` stays valid).
- **Meaning first, then naturalness, then length** (operator). The gate is a secondary check.

## Open

1. **Size.** Fine-tune Gemma-4-26B-A4B (smoke passed; the full run waits for the operator). The merged model's
   fused-expert LoRA and its GGUF conversion are untested.
2. **Repair rows** (777, 2.5% of the set) are the weakest targets (one invents content). Cut them first if a
   later round pads more.
3. **Judge noise.** One Claude judge per passage; run-to-run differences of 3-4 points. A second judge family
   would tell more.
4. **Interpretation cache** from the app as extra data: not done.

## Layout

```
config/                  corpus manifests, train configs (round 2/3/5, think1, 26B), teacher guidance
src/rnmath/              prompt.py (ported), app_check.py (the app's verdict), speech_check.py, symbols.py
scripts/                 teacher.py, rejudge.py, seed_teacher_logs.py, make_*_set.py, HF job and quantisation scripts
train/                   train_vlm.py (data path), train_unsloth.py (model side)
eval/                    gate.py, meaning_check.py, meaning_judge.md, meaning ids (v6 and current)
docs/                    experiment-log.md, plan-after-109.md
tests/                   prompt sync, user text layout, app check, speech checks, symbols, teacher target choice
data/out/, artifacts/    exports, rows, adapters, GGUFs (gitignored)
```
