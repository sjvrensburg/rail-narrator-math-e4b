# rail-narrator-math-e4b

A LoRA fine-tune of **Gemma-4-E4B-it** that replaces rail-narrator's frontier-API maths
interpretation (the app's default mode, `MathMode.Interpret`). Input: the page crop of a
passage, its garbled text layer, optional formula-model LaTeX, and the text around it. Output: the
plain sentences a narrator would say in its place.

**Status: data generation in progress; training not run.** The teacher is DeepSeek. Its image
input was confirmed by one probe call. The training script is written but not yet run on this box.

## Why this design

rail-narrator sends frontier models four kinds of request. The default path, `MathMode.Interpret`, is the one
every user hits, so it is the one this model replaces. Its prompt is `math-interpret/5`
(`rail-narrator/src/RailNarrator.Inference/MathInterpreter.cs`). The output is speech, not JSON.
A sentence with inline maths needs the page image, because the formula model only reads display
equations. The model is therefore multimodal, on the local Gemma-E4B and its `mmproj`.

## Pipeline

```
rail-narrator/tools/RailNarrator.InterpretExport   (C#, no model calls)
   │  the exact request the app would send: crops, text layer, context, LaTeX
   ▼
data/out/export-<doc>/passages.jsonl + img/
   │  scripts/teacher.py generate   (DeepSeek, via obsidian-keys; keeps speech_check passes)
   ▼
data/out/targets-<split>.jsonl      split BY DOCUMENT: train docs ≠ eval docs
   │  train/train_vlm.py            LoRA r16/a32, text decoder only, loss on the reply only
   ▼
artifacts/adapter/final  →  merge + mmproj → llama-server (to do: adapt cavegemma's merge)
   ▼
eval/gate.py                       same held-out passages: stock vs tuned, same night
```

## Running it

```bash
# 1. Export a document (no model calls). Layout and formula models live in ~/.local/share/rail-narrator/models.
dotnet run --project ../rail-narrator/tools/RailNarrator.InterpretExport -- paper.pdf \
    ~/.local/share/rail-narrator/models/docling-layout-heron.onnx \
    --out data/out/export-<name> --formula-model ~/.local/share/rail-narrator/models/PP-FormulaNet_plus-M.onnx

# 2. Probe DeepSeek with one image (one paid call). Read the reply before generating.
~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/teacher.py probe data/out/export-<name>/passages.jsonl

# 3. Generate training rows for a document.
~/.local/bin/obsidian-keys run DEEPSEEK_API_KEY -- .venv/bin/python scripts/teacher.py generate \
    data/out/export-<name>/passages.jsonl data/out/targets-<split>.jsonl --thinking high --workers 8

# 4. Tests (prompt sync against MathInterpreter.cs, layout of the user text, speech checks).
RAIL_NARRATOR_SRC=../rail-narrator .venv/bin/python -m pytest
```

The key is never exported into the shell. `obsidian-keys run` hands it to that one process only
(see `~/obsidian-desktop/docs` and its `bin/obsidian-keys`).

## Decisions

- **Teacher: DeepSeek `deepseek-flash`.** Chosen by the operator. DeepSeek's Terms of Use (section
  4.2(3), as fetched) permit using outputs for training other models, "as long as such usage is
  legal and adhere to these Terms". Keep the date of that copy with the data. Its vision support
  was checked by one probe call, not from DeepSeek's documentation.
- **Requests match the app.** The teacher and the student get the same system text and the same
  user text (`src/rnmath/prompt.py`), with crops first. The one exception (operator's decision, 2026-11-29): the teacher may get
  extra guidance appended to the system text (`--guidance config/teacher-guidance/<name>.md`). It clarifies
  the app's rules without changing the task; the student and the gate always see the plain app request,
  so the better behaviour is trained into the weights. Each row records which guidance produced it. A row's narration is kept only if it passes
  `speech_check`, which mirrors the prompt's rules: no symbols, no markdown, no quotation marks, no
  mention of the image or text layer, no citation markers, no preamble, and a length limit.
- **Split by document.** Eval passages must come from papers the training never saw.
- **Model: Gemma-4-E4B-it, bf16 LoRA r16/a32.** The same base and LoRA settings as
  cavegemma-e4b. Image tokens increase the sequence length, so `max_seq_length` is provisional.

## Open questions

1. **Coverage.** Passages are whatever the app's layout model finds. Check that the export covers
   the cases that matter: long sentences with inline maths, lead-ins to equations, and tables that
   are not narrated.
2. **Teacher quality.** Read a sample of training rows by hand before scaling up. A systematically
   wrong teacher produces a systematically wrong student.
3. **Meaning checks.** `speech_check` tests form, not meaning. Some check of meaning against the
   page is needed, by hand or by a stronger judge. The gate does not provide it yet.
4. **Image budget.** The processor's image token count per crop affects memory and speed. Check it
   in the `--prepare-only` run.
5. **Interpretation cache.** The app caches its frontier answers. If the cache is still on disk, it
   can be matched against the exports (same crops, same keys) as extra training data. Not done.

## Layout

```
config/train.toml        model, LoRA, data paths, provisional gate
src/rnmath/prompt.py     math-interpret/5 system text and user-text builder (ported)
src/rnmath/speech_check.py  mechanical rules from the system prompt
scripts/teacher.py       DeepSeek probe and generation
scripts/fetch_base.sh    pinned base download
train/train_vlm.py       LoRA trainer, loss on the reply only (NOT RUN)
eval/gate.py             held-out gate per served model
tests/                   prompt sync vs MathInterpreter.cs, user text layout, speech checks
data/out/                exports and generated rows (gitignored)
```
