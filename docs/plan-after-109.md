# Plan for when rail-narrator#109 is addressed

Status at pause (2026-12-01; resumed and carried out 2026-12-01/02, see experiment-log.md): round 2 is the best model (v6 gate 90.5%, ~13% wrong in the meaning
check, DeepSeek ~5%). Round 3 (on-policy repairs) gained nothing. Thinking model 1 is trained but
not evaluated on meaning. #109 shows that the app's "mostly reads notation" repair (and, less often,
the length repair) makes notation-dense answers less accurate. Our targets include those repairs, and
the gate rewards them. Everything below waits on the app's fix, because the fix changes the contract:
prompt, validator and/or when a repair happens.

## 0. Read the fix (no cost)

1. Read the rail-narrator change. Write down what changed: prompt text and `VERSION`, `MaxNotationShare`
   and its counting, when a repair is sent, whether the app may now speak the first answer.
2. `git pull` in `../rail-narrator`. Port any prompt or repair-request change into `src/rnmath/prompt.py`
   and bump `VERSION`. Run `RAIL_NARRATOR_SRC=../rail-narrator .venv/bin/python -m pytest` and check that
   `test_prompt_sync.py` ran, not skipped.
3. Rebuild the pinned tool in `artifacts/app-tool/` from that commit and update `SOURCE.txt`. Rebuild the
   shared `~/.local/opt` install from the same commit.
4. If the app's repair logic changed (e.g. it keeps the first answer when the repair loses content),
   mirror it in `eval/gate.py` and `scripts/teacher.py`. Both copy the app's one repair turn, so the gate
   must keep measuring what the app speaks.
5. Decide what our symbol filter (`rnmath.symbols`) is for after the fix. Keep it if repairs can still
   drop names.

## 1. Re-export with the current extraction (no cost; operator go-ahead for heavy runs)

The main exports predate rail-narrator's #97 fixes. On the eval papers the current tool finds 12% more
passages and halves the odd characters (log, "what the current extraction changes"). Do it once, here:

1. Stop the resident llama services (`bash ~/Projects/caveowl/takedown_servers.sh`). Run `scripts/memlog.sh`.
2. Re-export all 250 papers (150 original + 100 extension) with the pinned tool, so train and eval come
   from the same extraction. Keep the split by document (`config/corpus.jsonl`, `corpus-ext1.jsonl`).
3. Run `scripts/compare_exports.py` old vs new as a record, then `restore_servers.sh`.
4. Regenerate `eval/meaning300-ids.txt` on the new eval export (same seed, 300 passages). The old ids
   do not carry over; record that the meaning numbers start a new series.

## 2. Re-judge and re-baseline (no DeepSeek cost)

1. `scripts/rejudge.py` on every stored teacher target under the new validator. Count how many targets
   change status: refused targets now accepted, and repaired targets whose first answer would now pass.
2. Gate the stock model, round 2 and DeepSeek's reference answers on the new export and validator. Run
   one llama-server at a time (Vulkan fault with three).
3. Meaning check (300, blind, 4 judges): stock, round 2, DeepSeek. This is the new baseline.
4. Repeat the refused-first check (`data/out/meaning/refused-first`, `--ids` / `@first` / `--extra`)
   on whatever the new validator still refuses, to confirm the fix removed the accuracy loss.

## 3. Rebuild the targets (paid only where answers are missing; estimate and approve first)

Targets follow the fixed contract:

1. Where DeepSeek's first answer passes the new validator, it becomes the target (no repair). Most of
   today's 2,412 + extension repairs should revert to their first answers, and the logs hold them
   (`attempts[0]`), so this costs nothing.
2. Where a passage is new in the re-export, or the stored first answer was built from a changed text
   layer, ask DeepSeek again. Estimate first (~$0.0007 per passage off-peak, thinking high); the
   remaining budget is what is left of the final $59.54. The original 150 papers' targets were
   estimated at ~$10 if they all need regenerating. Get the operator's approval before running.
3. Keep repair exchanges only where the new app still repairs, and only repairs that pass the meaning
   guard (symbol filter, plus a check that the repair does not drop formula terms. Add the latter to
   `rnmath.symbols` if #109's fix does not cover it).
4. Thinking notes: the existing notes attach to first answers by id; reuse them where the target is
   unchanged. Notes for repair turns (from logged repair reasoning, 12,208 available) only if repair
   exchanges remain, at ~$0.00015 each (approve first).
5. Read ~30 rebuilt targets by hand, notation-dense ones included, before training (CLAUDE.md).

## 4. Train (HF Jobs; operator go-ahead)

1. Smoke test the batched path first (batch 4, accumulation 4) on a few hundred rows: losses must match
   batch 1 within noise. Then train round 5 from the base (not from round 2, whose targets were the old
   repairs), 1 epoch, lr 1e-4, the round 2 recipe otherwise. Bundle as a tar, image `python:3.12`.
2. If thinking stays in scope: train the thinking variant in the same run's data (noted and plain first
   answers, and noted repair turns if repairs remain), so thinking on and off are one model.
3. Merge and GGUF (`scripts/merge_and_gguf.sh`), Q8_0 first.

## 5. Evaluate (no DeepSeek cost)

1. Gate round 5 (and thinking on/off) on the new export, one server at a time.
2. Meaning check, 300, against the new baselines from step 2, with a paired sign test vs round 2 and vs
   DeepSeek. The decision rule is meaning first (fewer wrong), then naturalness, then length. The gate
   must not fall below the app's threshold.
3. If thinking on is not significantly better on meaning than thinking off, ship thinking off (latency).

## 6. Ship and write up

1. Quantise the chosen model: imatrix Q4_K_M on training conversations, Q8_0 mmproj. Gate it and run
   the meaning check against Q8_0.
2. Update `README.md` and `CLAUDE.md` (prompt version, pinned tool commit, model choice).
3. Distil `docs/experiment-log.md` into the single recipe and the blog article. Include the negative
   results: round 1's broken repair turn, round 3's on-policy round, #104 and #109 (a validator that
   rewarded dropping content), and the multi-server Vulkan fault.
4. Housekeeping: remove old checkpoints under `artifacts/`, and delete the HF bundle repo once its data
   is in the final recipe. Move model specifics into one profile for a re-run on another Gemma 4 variant.

## Not done at pause

- Thinking model 1 meaning check: not run. Its gates were stopped at 2,400 (off) and 1,000 (on).
- `--no-think-repair` gate: not run.
- Stock model's v6 gate on the old export exists; no further baselines on the old export are planned.
