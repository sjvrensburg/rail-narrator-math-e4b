# Recipe: a local maths narrator from a frontier teacher

What was done, in the order it has to be done, with the numbers that justify each choice. The running
record (every run, cost and dead end) is `docs/experiment-log.md`; this is the distilled version for a re-run,
for example on another Gemma 4 variant.

## Round 6 (`math-interpret/8`): what changed since the numbered steps below

The steps below were run for `math-interpret/7` (round 5). When rail-narrator moved to `/8` (v0.1.18: a casual listener with the page at hand,
counting subscripts and sum limits left out, a symbol's name said once, at most 1.5x a reading of the notation) the same recipe was re-run,
with these differences:

- **Contract.** Pin the new build in `artifacts/app-tool` (`SOURCE.txt`), take `SYSTEM` from its `prompt` output, add the repair clause for a symbol read with
  too many marks. `rnmath.symbols` treats a bare base letter ("x" for "x sub t") as keeping the symbol.
- **Data.** Re-export (`corpus-v8`, Heron layout; the eval passages came out identical to `corpus-v7`). Teacher guidance `config/teacher-guidance/d-v8.md`
  is `c-scoped.md` without the lines that told the teacher to keep `sub` and read every index. 30,496 kept rows from 217 train documents, about $26.
  Training rows are plain first answers plus repair exchanges, no thinking notes (`scripts/make_round5_set.py --no-notes`).
- **Training.** `config/train-round6.toml` (round 5's recipe), 1,828 steps, 5 h 37 min on an A100 (~$14). **Pass `--timeout` to `hf jobs run`**
  (the default kills a run after about 40 minutes) and pin `unsloth_zoo==2026.11.13` (newer releases crash on Gemma-4's per-layer `head_dim`).
- **Judging.** The form gate separates the models again under `/8`. For meaning use `eval/meaning_judge_v8.md`: the `/7` rubric counts a left-out
  index as an omission, which `/8` asks for. Result for the E4B: 9% wrong against 6% for the `/7` model on the same passages and 4% for the teacher;
  shorter and more natural answers (see the model card).

## 0. Fix the contract before generating anything

The task is whatever the app does: its prompt (`math-interpret/7`), its request builder, its validator and its
one repair turn. Port the prompt (`src/rnmath/prompt.py`, `tests/test_prompt_sync.py` fails on drift), pin the
validator build (`artifacts/app-tool`, `SOURCE.txt`), and treat results judged by different validator versions
as incomparable. **Lesson 1:** the first rounds were trained on targets the validator then rewarded for
dropping content (rail-narrator#104, #109: the "mostly reads notation" repair turned omissions of 0-1% into
36-45%). Check what the validator rewards on a sample, by meaning, before you build on it.

## 1. Corpus and export

250 arXiv papers (pre-2023, CC0 / CC BY / CC BY-SA; `scripts/curate_arxiv.py`, `config/corpus.jsonl`), split by
document: 220 train, 30 eval. Export with the app's own tool, never a reimplementation:

```bash
artifacts/app-tool/rail-narrator-interpret-export export --corpus config/corpus.jsonl \
    --pdf-dir data/corpus/pdf --out data/out/corpus-v7        # 34,154 passages, ~4 h with the layout and formula models
```

Re-export when the app's extraction changes (the `/7` export found 12% more passages and halved the odd
characters on the eval papers). Meaning-check ids are drawn once per export:
`eval/meaning_check.py ids --root data/out/corpus-v7` (300 passages, seed 42).

## 2. Teacher targets

DeepSeek `deepseek-flash`, thinking high, teacher-only guidance `config/teacher-guidance/c-scoped.md` (never in
the student's prompt), the app's one repair turn, the app's validator as the filter:

```bash
obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/teacher.py probe <passages.jsonl>
obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/teacher.py generate-corpus data/out/corpus-v7 \
    --out-dir data/out/teacher-v7 --split train --thinking high --guidance config/teacher-guidance/c-scoped.md
```

The target is **what the app speaks** (`rnmath.app_check.spoken_after_repair`): an accepted answer, else a first
answer refused for style alone. It must also pass `speech_check`'s prompt rules, and a repair must not drop the
passage's symbols (`rnmath.symbols`). When the validator changes, re-judge stored logs for free
(`scripts/rejudge.py --teacher-logs`), reseed (`scripts/seed_teacher_logs.py`) and ask the teacher only for what
is new: under `/7`, 21,177 of 30,838 training passages were reused and 9,673 asked, $5.4 at off-peak prices
(~$0.0006 per passage). Whole project teacher cost: ~$36 (~$30 before the `/7` rebuild, which was $5.6 including the new reference answers), notes and references included.
Then `teacher.py refilter` and `merge`, and read ~30 targets by hand, dense ones included.

## 3. Training set

`scripts/make_round5_set.py`: every kept target once. A repaired target becomes a repair exchange (the refused
first answer and the app's repair request are the prompt); a first answer carries its thinking note if one was made
for exactly that answer, else it is a plain row (thinking off). 30,703 rows: 13,077 noted, 16,849 plain, 777
repair (2.5%, down from ~19%). **Lesson 2:** a repaired answer is not a first answer; training on it as one
taught the model to omit.

## 4. Training (HF Jobs, A100 80 GB, ~$11)

LoRA r16/a32 on the text decoder only (attention + MLP; the vision tower and the stock `mmproj` stay valid), from
the base, lr 1e-4 cosine, 1 epoch, loss on the reply only, 16 rows per step, Unsloth:

```bash
bash scripts/make_hf_bundle.sh artifacts/hfjob/bundle-r5 config/train-round5.toml ...   # rows + referenced images + code
hf upload <you>/rnmath-round5-bundle artifacts/hfjob/bundle-r5 . --repo-type dataset
hf jobs run --flavor a100-large --timeout 8h --secrets HF_TOKEN --env BUNDLE=... --env CONFIG=config/train-round5.toml \
    --env OUT_REPO=<you>/rnmath-round5-adapter -d python:3.12 bash -c '... bash /tmp/b/run.sh'   # scripts/hfjob_run.sh
```

Batch 4 x 4 matched batch 1 x 16 in loss but peaked at 70.5 of 80 GiB, so the run used 2 x 8 (47 GiB, 8.5 s per
step, 1,905 steps, held-out loss 0.17). Smoke-test any new config on 400 rows and 12 steps first; it caught the
26B's chat template (an empty thought channel in the generation prompt) and its expert LoRA.

## 5. Merge, quantise, serve

`scripts/merge_and_gguf.sh` (merge, BF16 GGUF, Q8_0; check the embedded chat template equals the stock file's), then
`scripts/make_calib.py` + `scripts/quant_r5.sh` (importance matrix on 1,300 training conversations, Q4_K_M, 5.3 GB).
Serve one llama-server at a time with the stock `mmproj` (`scripts/serve_e4b.sh`; three at once faulted Vulkan).

## 6. Evaluate

- **Gate** (`eval/gate.py`): the app's validator and repair turn on every eval passage. Under `/7` it passes
  everything (stock 97.7%, round 5 99.9%): a regression check only.
- **Meaning check** (`eval/meaning_check.py`): 300 held-out passages, blinded and shuffled, 2-4 systems per run,
  one judge agent per batch of 75 with its own scratch folder, verdict files validated, paired exact sign tests on
  "wrong". **Compare systems inside one run only**: the same answers moved 3-6 points between judge runs.
- Decision rule: fewer wrong answers first, then naturalness, then length.

| | wrong | omits | pads |
|---|---|---|---|
| stock E4B | 22-27% | 19-26% | 20-25% |
| round 2 (old contract) | 9-15% | 10-13% | 10-13% |
| round 5 | 8-10% | 3% | 2% |
| DeepSeek | 2-4% | 2-8% | 3-7% |

Thinking on: no gain (14 vs 14 wrong), 2.3x tokens: off. Q4_K_M vs Q8: wrong only in Q4 on 8 passages, only in Q8 on 5 (p = 0.58): ship Q4.

## 7. What did not work

- **Round 1:** the repair turn was missing from training; the student never saw a repair request.
- **Round 3** (on-policy repairs of the student's own refusals): no gain over round 2.
- **Validator-driven repairs** (#104, #109): the repair bought a pass by dropping terms. Fixed in the app, not by us.
- **Three llama-servers at once:** Vulkan faults that look like model quality (`<unusedNN>` tokens). One at a time.
- **Thinking notes:** learned and harmless, but they do not improve meaning.

## 8. Size

The same recipe run on three sizes (`config/train-e2b.toml`, `train-round5.toml`, `train-26b.toml`; E2B ~$10, E4B ~$11, 26B on an H200 ~$35):

| model | stock wrong | tuned wrong | Q4_K_M size (wrong) |
|---|---|---|---|
| E2B | 41% | 11-12% | 3.4 GB (13%) |
| E4B | 22-27% | 8-10% | 5.3 GB (10%) |
| 26B-A4B | 8% | 3% | 16.8 GB (3%) |

`config/models.toml` holds everything that differs per variant (base repo and revision, config, HF flavour, trainable-parameter count, mmproj,
calibration text, GGUF names, sizes); a re-run on another variant copies a block. Held-out loss falls with size (0.196, 0.172, 0.153). The 26B needs LoRA on the fused experts and its chat template's empty thought channel
handled in `train_vlm.encode`; its imatrix calibration text must be rendered with its own template. Quantise with an importance matrix: no
measurable loss at any size. MTP drafters (`-it-assistant`) give 1.2-1.5x for a single stream and nothing at 4+ concurrent requests; bulk work gains
more from concurrency (4 requests = 1.8x). Running the whole app locally (layout, OCR, TTS) may be out of reach for many users.
