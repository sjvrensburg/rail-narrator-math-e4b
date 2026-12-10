# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Working rules

- **Purpose.** Replace rail-narrator's frontier-API maths interpretation (default `MathMode.Interpret`)
  with a local LoRA on Gemma-4-E4B-it. The app's prompt (`math-interpret/8`, `MathInterpreter.cs`; rail-narrator
  `fe51b89`, v0.1.18) is the contract. Follow it; do not change the task to suit the model.
- **Prompt sync.** `src/rnmath/prompt.py` is ported from `MathInterpreter.cs`. If the C# changes, update
  the Python, bump `VERSION` on both sides, and run `pytest`. `tests/test_prompt_sync.py` must pass.
  The app's validator is pinned too: `rnmath.app_check` uses `artifacts/app-tool/` (a build of
  rail-narrator's `tools/RailNarrator.InterpretExport`, commit in `SOURCE.txt`) before the copy on PATH.
  When the app's prompt or validator moves, rebuild it there and re-judge stored answers
  (`scripts/rejudge.py`, `--teacher-logs` for teacher logs); results judged by different validator
  versions are not comparable. The pinned build is `fe51b89` (`/8`; `/7` build kept in `artifacts/app-tool.v7`; `check` reports `speakable`, reads `formulas`).
- **Exports are the source of inputs.** Requests come from `rail-narrator/tools/RailNarrator.InterpretExport`,
  which reuses the app's own planner and crops. Do not re-implement cropping here.
- **Teacher is DeepSeek (operator's decision).** Keys come only through `obsidian-keys run DEEPSEEK_API_KEY --`.
  Never print, log or write a key. Never put one in the shell or in a file. Before a large generation run,
  make sure the operator has approved it: each run sends the operator's documents to DeepSeek.
- **Terms.** DeepSeek's Terms of Use (section 4.2(3), as fetched) permit training other models on outputs.
  The copy and date go with the data.
- **Local model at serving time.** The fine-tune runs locally. A frontier model is not a fallback in this project.
- **Probe before generating.** `teacher.py probe` must succeed on the current model id before `generate`.
- **Training, merging and serving need the operator's go-ahead** (granted for the 2026-12-01/02 session,
  incl. running `takedown_servers.sh` / `restore_servers.sh` and HF Jobs for round 5; a full 26B run and any
  other large spend were NOT covered and the harness refused them). Training runs on HF Jobs; the local GPU's
  unified memory is held by the llama-server units, so gates run one server at a time with them down.
  `restore_servers.sh` can misfire on a shell command that mentions "imatrix"/"merge": check the GPU, then `CHECK_GPU=0`.
- **No hand-written training rows.** Targets come only from the teacher. A row is kept only if the
  app's own validator accepts it (`rail-narrator-interpret-export check`, via `rnmath.app_check`) and
  it passes `speech_check`'s prompt rules; the app's length rule replaces ours. A refused first answer
  gets the app's one repair turn, as in the app (operator's decision, 2026-11-29). The target is what
  the app speaks: from `math-interpret/7` that includes a first answer refused for style alone
  (`speakable`) when its repair is not accepted (`teacher._target`; operator's decision, 2026-12-01;
  rail-narrator#109). A repair that
  passes "mostly reads notation" by dropping the passage's symbols is refused too
  (`rnmath.symbols`; operator's decision, 2026-11-30; rail-narrator#104).
- **Licensed corpus only.** Training and eval documents come only from `config/corpus.jsonl`
  (arXiv, pre-2023, CC0/CC BY/CC BY-SA; built by `scripts/curate_arxiv.py`). The earlier garch,
  caporin and francq papers have unknown licenses and stay out (operator's decision, 2026-11-29);
  their data sits in `data/out/excluded-unlicensed/` for reference only.
- **Split by document.** Eval passages come from documents not in training. Use the `split` field in the manifest.
- **The gate separates models again under `/8`** (first answer passes: stock 82%, round 5 95%, round 6 97%; the app would speak 96% / 100% / 99.7%; threshold 90%). Under `/7` it did not.
- **Meaning is not checked by the gate.** Use `eval/meaning_check.py` (blind judges, one scratch folder each,
  compare systems inside one run only) and read a sample of targets and held-out replies by hand.
- **Shipped E4B (2026-12-10, operator's choice):** round 6 (`/8` contract), thinking off, Q4_K_M with an imatrix on training conversations
  (`scripts/after_r6.sh`). Round 6 is shorter and more natural than round 5 but a little less accurate (9% vs 6% wrong, p = 0.07; the 26B for `/8` is in training).
  Round 5 (`/7`) was the E4B before; thinking on gave no gain. Judge `/8` answers with `eval/meaning_judge_v8.md`; HF Jobs need `--timeout`. Details and the 26B probe: `docs/experiment-log.md`, `README.md`.

## Commands

Use the project venv (`.venv/bin/python`); `pytest` reads `pythonpath = ["src"]` from `pyproject.toml`.
The venv follows cavegemma-e4b's recipe: Python 3.12, ROCm torch from the shared `~/venvs/torch-rocm`
via a `.pth` file (never install into torch-rocm, never pull torch from PyPI: that is a CUDA build and
sees no GPU), plus transformers 5.17.0, peft 0.21.0, accelerate 1.15.0. Never set `HSA_OVERRIDE_GFX_VERSION`.

```bash
uv venv --python ~/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12 .venv
echo ~/venvs/torch-rocm/lib/python3.12/site-packages > .venv/lib/python3.12/site-packages/zz-torch-rocm.pth
printf 'torch\nnumpy\n' > /tmp/excl.txt
uv pip install --python .venv/bin/python --excludes /tmp/excl.txt transformers==5.17.0 peft==0.21.0 accelerate==1.15.0 pillow pytest ruff
```

```bash
# Tests. test_prompt_sync.py is SKIPPED (not failed) if the C# source is missing, so check it ran.
RAIL_NARRATOR_SRC=../rail-narrator .venv/bin/python -m pytest
.venv/bin/python -m pytest tests/test_speech_check.py -k <name>     # one test
.venv/bin/ruff check .                                               # lint (line length 100)

# Teacher (paid calls; see rules above). --limit N caps a generate run.
~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/teacher.py probe <passages.jsonl>
~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/teacher.py generate <passages.jsonl> <targets.jsonl> --thinking {off,low,high,max} [--guidance config/teacher-guidance/<name>.md] [--workers N] [--log-all <file>]

# Base model: bash scripts/fetch_base.sh [--tokenizer-only]   (pinned revision, shared with cavegemma-e4b)
# Training dry run (tokenises and prints the loss mask; no training): needs operator go-ahead for the real run
.venv/bin/python train/train_vlm.py --config config/train.toml --prepare-only
# Gate against an OpenAI-compatible server with images (llama-server + mmproj)
.venv/bin/python eval/gate.py <held-out passages.jsonl> --endpoint http://<host>:<port>/v1 --model <name> --report <out>
```

Export command (C#, sibling repo `../rail-narrator`) is in `README.md` under "Running it".

## Architecture

The pipeline is export → teacher → train → merge/serve → gate; `README.md` has the diagram, decisions
and open questions. Points that need several files to see:

- **Teacher-only guidance.** `teacher._teacher_messages` appends `config/teacher-guidance/*.md` to the
  app's system text for the teacher only. Never route guidance into `_messages`, the gate or training.
- **One request builder, three consumers.** `scripts/teacher.py::_messages` builds the exact app request
  (system text, crop images as base64 `image_url` parts *before* the text, then
  `prompt.build_user_text_from_record`). `eval/gate.py` imports `_messages` from `teacher` so stock,
  tuned and teacher see identical inputs. `train/train_vlm.py` rebuilds the same conversation for the
  processor. Change the request shape in one place and the others must follow.
- **The app's validator is the filter and the metric.** `rnmath.app_check.AppChecker` keeps one
  `rail-narrator-interpret-export check` process open and asks it per answer; `teacher.py generate`
  and `eval/gate.py` both use it, plus `prompt_rule_problems` (speech_check without its length rule).
  The tool also exports passages (`export --corpus config/corpus.jsonl --pdf-dir data/corpus/pdf`)
  and prints the app's prompt (`prompt`).
- **`speech_check.problems()` keeps the prompt rules the app does not test.** It mirrors the system
  prompt's mechanical rules (no symbols/markdown/quotes/citations/preamble, no mention of the image or
  text layer). Its length limit is kept for reference but not applied to rows or the gate. Changing
  it changes which teacher rows are kept *and* the gate pass rate.
- **Record shapes.** Export `passages.jsonl` rows carry `id, document, page, kind, has_display_equation,
  text_layer, context_before/after, images` (paths relative to the export dir), plus formula LaTeX.
  `generate` writes the same row plus `target` (the app's cleaned answer), `teacher, teacher_model,
  thinking, guidance, repaired, usage, prompt_version` (and `first_reply` when repaired), with `images` rewritten
  **relative to the output file**, which is where `train_vlm.py` resolves them.
- **Train/eval split is by file.** `config/train.toml [data]` points at `targets-train.jsonl` and
  `targets-eval.jsonl`; the split is made by choosing which document exports feed which file
  (e.g. `export-eval-*` for held-out docs), not by any code.
- **Training specifics.** LoRA r16/a32 on the text decoder only (regex in `config/train.toml`), so the
  stock vision tower and `mmproj` stay valid for llama-server; the crop images are in every row's input.
  Loss is masked to the reply by rendering the prompt alone and asserting it is a token prefix of the
  full conversation; repair rows (`repair_turn`) put the refused first answer and the app's repair
  request in the prompt, and `thinking_note` rows put a note in the thinking channel (it carries loss).
  Training runs with `train/train_unsloth.py` (shares `train_vlm.py`'s data path), locally or on HF Jobs
  (`scripts/hfjob_run.sh`, bundled by `scripts/make_hf_bundle.sh`); `make_collate` batches rows. Merge and GGUF: `scripts/merge_and_gguf.sh`.
- `data/out/` and `artifacts/` are gitignored and hold exports, generated rows, base weights and adapters.
