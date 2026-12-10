# Experiment log

Chronological record of what was run, what it cost and what it showed, kept so the project can be
distilled into one reproducible recipe and a write-up. Numbers are from the runs themselves (logs
under `data/out/` and `artifacts/`, gitignored). Times are SAST.

## Fixed points

- **Task contract:** rail-narrator's interpret prompt (`MathInterpreter.cs`), `math-interpret/5`
  until 2026-11-30 20:10, then `/6` (rail-narrator#104), then `/7` from 2026-12-01 (rail-narrator#109,
  validator and fallback only; prompt and repair text unchanged). Validator pinned in
  `artifacts/app-tool/` (rail-narrator `0fcf758`, rebuilt at `f9cd624` on 2026-12-01, then at
  `215f4ea` (v0.1.13) for `/7`; the shared `~/.local/opt` install follows the same commit, the
  previous builds kept as `.prev`).
- **Base:** `google/gemma-4-E4B-it` @ `ee0ef6023621cff504d758262d4e04895a5af4a2`. LoRA r16/α32 on the
  text decoder only (q/k/v/o, gate/up/down; 34,881,536 trainable params). Stock mmproj stays valid.
- **Teacher:** DeepSeek-V4.1-Flash (`deepseek-flash`), thinking `high`, teacher-only guidance
  `config/teacher-guidance/c-scoped.md`, the app's one repair turn, kept only if the app's validator
  and the prompt rules (`speech_check`, and from 2026-11-30 the symbol filter) accept the answer.
- **Corpus:** arXiv, pre-2023 text, CC0/CC BY/CC BY-SA (`config/corpus.jsonl`). 150 docs (120 train /
  30 eval), split by document; +100 train docs on 2026-11-30 (`config/corpus-ext1.jsonl`), eval unchanged.
- **Eval:** `eval/gate.py` (app validator + repair turn: form only) and the blind meaning check
  `eval/meaning_check.py` (accuracy / naturalness / verbosity on the fixed 300 eval passages in
  `eval/meaning300-ids.txt`, Claude judges, answers shuffled).

## Hardware and speed

- Local: GMKtec EVO-X3, AMD Strix Halo (gfx1151), 128 GB unified memory, ROCm torch 2.11.
  Plain peft bf16 LoRA 0.129 samples/s (72.9 GiB GTT); Unsloth 0.197 (20.7 GiB); Unsloth without
  gradient checkpointing **0.274 samples/s** (45.7 GiB), losses identical to bf16 noise.
- HF Jobs A100 80 GB ($2.50/h): Unsloth, batch 1, ~10 s per 16-row step (~1.6 samples/s, ~6x local),
  30.4 GiB peak. Batching collator (2026-12-01) validated for batch > 1 (not yet used).
- A hard freeze at 21:04 on 2026-11-30 (no kernel log) with the resident llama services (~48 GB GTT)
  up alongside a student pass and an export; since then the services stay down during heavy runs and
  `scripts/memlog.sh` logs memory every 30 s.

## Data

| Set | Passages answered | Kept | Notes |
|---|---|---|---|
| Original 117 train docs (v5) | 12,891 | 12,138 (94%) | $9.01; 2,412 kept after repair |
| Extension 100 docs (v6 tool) | 17,106 | 15,592 (91%) | ~$12 off-peak; denser papers |
| Caveman thinking notes | 7,649 + 10,310 | — | $1.38 + ~$3; median 32 words / ~45 tokens |

Finding: **25% (615/2,412) of DeepSeek's accepted repairs passed "mostly reads notation" by dropping
the passage's symbols** (e.g. "d sub alpha … bisectors" → "the three lengths are those of the
bisectors"). Filed rail-narrator#104; fixed upstream in prompt `/6` (a name counts once; the repair
request asks to keep names). Our symbol filter (`rnmath.symbols`) refuses such repairs as targets.

## Models and results

Gate = after the app's repair turn, all 2,955 eval passages. Meaning = blind check, % wrong.

| Model | Training | Gate v5 | Gate v6 | Wrong (meaning) | Natural | Notes |
|---|---|---|---|---|---|---|
| Stock E4B | — | 84.7% | (pending) | 23–28% | 2.11 | too long on 17% |
| Round 1 | 12k rows, 1 ep, lr 2e-4 | 74.9% | — | — | — | repair turn broken: 677/770 repairs repeated the first answer |
| Round 2 | +2,412 repair exchanges + replay, lr 1e-4 | 89.8% | (pending) | 12–15% | 2.55 | repairs pass 58% (stock 39%, r1 5%) |
| Round 2 Q4_K_M | imatrix on train convs | 88.6% | — | ~15% | — | 5.30 GB vs 7.97 GB |
| Round 3 | on-policy repairs (v6) + filtered teacher repairs + replay | — | (pending) | (pending) | | 6,330 rows |
| DeepSeek (teacher) | — | ~89% (300) | — | **4–5%** | 2.60 | reference |
| Think 1 | 7.5k noted + 2k plain + 1.5k repair, from round 2 | — | (pending) | (pending) | | HF A100 |

## Decisions and why

- Unsloth over plain peft locally (2.1x); gradient checkpointing off (memory allowed it).
- Repair-exchange training (round 2): the student never saw a repair request in round 1.
- Symbol filter on repairs and replay (operator, 2026-11-30): the validator rewarded dropping names.
- Goal set by the operator: **accuracy and naturalness without excessive verbosity**; the gate is a
  secondary check (form only). Meaning check made standard.
- Thinking: the student learns 15–60-word caveman notes condensed from DeepSeek's traces (teacher
  summary, refused if it mentions guidance/rules or restates the answer), ~1–3 s latency on a laptop
  (estimate). One model, two modes, so thinking on/off is measured on the same weights.
- Training moved to HF Jobs (operator, 2026-12-01).

## Costs (to date)

DeepSeek ≈ $30 (all teacher work, notes, references, repairs). HF Jobs: think1 ≈ $5 + smoke tests.
DeepSeek budget is final at $59.54 (2026-12-01).

## Re-running the recipe (operator, 2026-12-01)

The finished recipe may be re-run from scratch, possibly on another Gemma 4 variant. Student-independent
artifacts are reused (corpus, exports, ~27.7k teacher targets, thinking notes, eval references), so a
re-run costs mainly GPU time plus ~$1-2 of DeepSeek per on-policy repair round. To make the recipe
variant-agnostic, move into one model profile: base id + revision, LoRA target regex and the expected
trainable-parameter guard (`train_unsloth.py`), mmproj path and GGUF name (`serve_e4b.sh`,
`merge_and_gguf.sh`), and `max_seq_length`.

## 2026-12-01: round 3 and the v6 baselines

v6 gate (all 2,955 eval passages; after repair): stock 85.8% (first 76.3%), **round 2 90.5% PASS**
(first 77.4%), round 3 89.3% (first 76.1%). Repairs that pass: stock 41%, r2 58%, r3 58%.
Meaning (300, three-way with DeepSeek): r2 13% wrong, r3 14%, DeepSeek 5%; r2 vs r3 15 vs 17
(p = 0.86); naturalness 2.58 / 2.54 / 2.59; length equal (42 words median).

**Negative result:** the on-policy repair round (round 3: the student's own refused answers repaired
by the teacher under v6, with the symbol filter) changed neither form nor meaning measurably.

**Serving fault:** round 3's gate had 27 first answers (0.9%) that were runs of `<unused32>`; none in
any other model or run. Not in the data or the weights (bf16 transformers and the BF16 GGUF answer
all 27 cleanly), and the Q8_0 GGUF answers them cleanly when served alone (sequential and 4-way).
They appeared only with three llama-servers (Vulkan) sharing the GPU. Treated as a llama.cpp fault
under concurrent load; the gate now warns on `<unused..>` output. Gate one server at a time.

Bug: `round3_v6.sh` waited with a bare `wait`, which also waited for its llama-servers; the chain
hung after the gates (finished by hand). Fixed to wait for the gate PIDs only.

## 2026-12-01: what the current extraction changes (eval papers re-exported)

The main exports (29 Nov ~10:00) predate rail-narrator's fixes for #97 items 1-5 (29 Nov 17:33, 30 Nov),
the subscript-sentence detection (29 Nov 13:42) and Core 0.95/0.96. Re-exporting the 30 eval papers with
`f9cd624` (`scripts/compare_exports.py data/out/corpus data/out/corpus-eval-v6`):

| | old | current |
|---|---|---|
| passages | 2,955 | 3,304 (+12%; sentences with maths 2,859 -> 3,208; displays 96 -> 96) |
| text layer | | 2,158 identical, 771 changed (26%), 375 new, 26 gone |
| odd characters (U+033A, U+FFFD, private use) | 1,624 | 779 |
| formula-model disagreements | 42 | 32 |

Not switched mid-experiment (results would not compare). For the final recipe: re-export all 250 papers
with the current tool, regenerate teacher targets for the original 150 (~$10 off-peak), and baseline on
the new eval export from the start. The extension's 100 papers already use the current tool.

## 2026-12-01: thinking model 1 trained on HF Jobs

A100 80 GB, Unsloth, batch 1: 10,894 rows in 6,766 s (1.61 samples/s, ~6x local), 31.1 GiB peak,
train loss 0.392 (from 1.16 at step 10, as the notes were learned), ~$4.70. Started from round 2.
Served with llama-server `--jinja`: the thinking returns in `reasoning_content`, never in the answer.
First checks: ~100 more generated tokens per passage with thinking on (146-379 vs 51-237).

## 2026-12-01: what the "mostly reads notation" repair does to meaning

The app refuses an answer whose spoken notation exceeds 35% of its words (`MathInterpreter.cs`
`MaxNotationShare`); the prompt itself says a faithful reading of notation beats a confident wrong
meaning. Round 2's first answers on the 2,955 eval passages, by the passage's symbol density
(share of text-layer tokens that are symbols):

| density | passages | first refused (notation) | still refused after repair |
|---|---|---|---|
| 0-10% | 283 | 1.4% | 0.4% |
| 10-20% | 501 | 6.0% | 1.4% |
| 20-35% | 851 | 17.0% | 5.8% |
| 35-50% | 680 | 31.2% | 12.2% |
| 50%+ | 640 | 35.3% | 18.0% |

On the meaning-300 set DeepSeek's first answer is refused on 87 passages, round 2's on 73 (61 shared).
Stock is refused less (346 vs 617 of 2,955) because it paraphrases, and is wrong more often.

Blind check (`data/out/meaning/refused-first`, 3 Claude judges) of the 73 passages where round 2's
first answer was refused, four answers each: r2 first, r2 after repair, DeepSeek first, DeepSeek
after repair (DeepSeek's first = final on the 12 it was not refused). Judges call 56 passages "names"
(the notation is the content), 17 "mixed", **0 "plain"**.

| answer | correct | minor | wrong | omits | pads | natural |
|---|---|---|---|---|---|---|
| r2 first (refused) | 58% | 21% | 22% | 1% | 3% | 2.03 |
| r2 after repair | 27% | 40% | 33% | 36% | 23% | 2.19 |
| DeepSeek first | 90% | 10% | **0%** | 0% | 1% | 1.96 |
| DeepSeek after repair | 44% | 47% | 10% | 45% | 18% | 2.40 |

Paired wrong: r2 first vs repaired 1 vs 9 (p = 0.021); DeepSeek first vs repaired 0 vs 7 (p = 0.016).
**On these passages the repair turn makes answers worse:** it buys the rule's pass by dropping terms,
symbol names and clauses (omissions 0-1% -> 36-45%) or by paraphrasing loosely (padding up), for a
small gain in naturalness. The symbol filter catches dropped names only, not dropped terms. Repaired
teacher answers (about 19% of targets) and the repair exchanges were trained on, so this also shaped
the student. Caveats: one judge per passage, refused passages only, Claude judges.

Filed as rail-narrator#109 (2026-12-01). Work paused on the operator's instruction; plan in
`docs/plan-after-109.md`.

## 2026-12-01: thinking model 1 gates (stopped early)

Stopped at the operator's request; partial results only (gate after repair; round 2 at the same
point in brackets): thinking off 2,400/2,955: first 71.8%, after repair 88.1% (r2 ~89.5%); thinking
on 1,000/2,955: first 66.1%, after repair 74.8% (r2 86.8%). Thinking on repairs poorly because
think1 had no repair rows with thinking notes (7,500 noted first answers, 2,000 plain, 1,500 repair
exchanges without notes). Diagnostic, 40 passages, thinking on: no cut-offs, no thinking leaked into
answers, median 31 words of thinking, ~100 tokens per answer. Given #109, the gate's repair gain is
partly a loss of meaning, so thinking on/off must be judged by the meaning check, not the gate.
`eval/gate.py --no-think-repair` (thinking off for the repair turn only) is ready but not run.

## 2026-12-01: rail-narrator#109 fixed (`math-interpret/7`); contract ported

rail-narrator PR #110 (`311fdff`, released as v0.1.13 at `215f4ea`). The prompt text and the repair
request are unchanged; only `VERSION` moved. What changed:

- **Notation share allowed follows the passage:** `max(0.35, passage share + 0.10)`, capped at 0.70.
  The passage share is the share of text-layer tokens that are not plain words or numbers
  (`PassageNotationShare`; glued symbols such as "rij" count as symbols).
- **Length cap takes in the formula LaTeX:** `max(500, 3 x text layer, 2.5 x formula LaTeX)`. `check`
  now reads `formulas` from the row (or `--passages`), so `rnmath.app_check` sends them.
- **First answer kept:** a verdict has `speakable` (refused for style alone: too much notation, or up
  to twice too long). When no answer is accepted, the app speaks the first speakable attempt (either
  turn) with a warning instead of the rule reading. An accepted repair is still preferred.

Ported: `prompt.VERSION`, `app_check` (`formulas` sent, `speakable` required, `spoken_after_repair`),
`eval/gate.py` (rows carry `spoken` per attempt and `spoken_attempt`; "the app would speak" now counts
kept answers; "accepted after repair" reported separately), `eval/meaning_check.py` (judges
`spoken_attempt`), `teacher.py` and `rejudge.py` (store `speakable`). Teacher target selection is
unchanged: still accepted-only.

Check, no model calls: replaying round 2's stored v6 gate report (`data/out/gate/v6-r2.jsonl`, 2,955
passages) through the new tool and `spoken_after_repair` gives first answers refused as mostly
notation 32 (was 617), too long 3 (67); spoken: first 2,907, repair 42, kept first 5, rule reading 1.
This matches the table in #109 exactly. The repair replay reuses stored repairs, so it holds only
where v6 also refused.

Symbol filter (`rnmath.symbols`): kept. Notation repairs fall to ~1% of passages but still happen,
and the filter guards those.

Target choice (operator's decision, 2026-12-01): the training target is what the app speaks, so a
first answer refused for style alone and kept after a failed repair becomes a plain first-answer
row (`teacher._target`). Prompt rules and the symbol filter still apply; a student's answer is never
a target. `refilter` now re-applies the symbol filter too (before, it re-checked only the prompt
rules, so it could have re-admitted a repair the filter had refused).

## 2026-12-01: all 250 papers re-exported with the `/7` tool (plan step 1)

`scripts/reexport_v7.sh`, pinned tool `215f4ea`, `config/corpus.jsonl` (220 train / 30 eval docs,
which includes the 100 extension papers) -> `data/out/corpus-v7`. 13:45-17:22 with the llama services
down (memory log `artifacts/memlog-reexport-v7.txt`: 117 GiB available throughout, tool <= 2 GiB).
250 exported, 0 failed: 34,154 passages (1,341 equations, 11,212 lead-ins, 21,601 sentences),
12,472 with a formula. `1411.2907` (replaced out on 2026-11-29, the tool failed on it) is no longer
exported. Its partial old export had reached `targets-round3` and `targets-think1`.

Old exports (`corpus` + `corpus-ext1`, manifest documents only) vs new (`data/out/compare/v7-*.txt`):

| | eval old -> new | train old -> new |
|---|---|---|
| passages | 2,955 -> 3,304 | 30,009 -> 30,850 |
| identical / changed / new / gone | 2,158 / 771 / 375 / 26 | 26,101 / 3,276 / 1,473 / 632 |
| displays | 96 -> 96 | 1,245 -> 1,245 |
| run-on (>1,500 chars) | 0 -> 0 | 17 -> 0 |
| odd characters | 1,624 -> 779 | 18,513 -> 10,776 |
| formula disagreements | 42 -> 32 | 329 -> 271 |

The eval numbers equal the `f9cd624` re-export above, so the `/7` change touched no extraction. The
train side changes less (the extension already used a recent tool).

Meaning check: new series. `eval/meaning300-ids.txt` is now drawn from `corpus-v7`
(`meaning_check.py ids`, 300 of 3,304, seed 42; 27 of 30 eval papers). Only 7 ids are shared with
the old set, now `eval/meaning300-ids-v6.txt` (the same command on `data/out/corpus` reproduces it
exactly, in order). `prepare --root` defaults to `corpus-v7`.

## 2026-12-01: step 2, re-judge and re-baseline under `/7` (plan step 2)

**Stored teacher answers re-judged** (`scripts/rejudge.py --teacher-logs`, against the passages each
answer was made for; logs in `data/out/teacher-v7judge`, `data/out/teacher-ext1-v7judge`). Where the
first answer now passes, the stored repair is dropped (the app would not have asked for it).

| | original (12,891) | extension (17,106) |
|---|---|---|
| first answers refused | 3,100 -> 376 | 4,009 -> 481 |
| targets kept | 12,087 -> 12,738 | 15,592 -> 16,984 |
| repaired target -> first answer | 2,119 | 2,227 |
| targets that are repairs | 2,407 -> 285 | 2,559 -> 400 |
| first answer kept for style alone | 12 | 43 |
| kept -> refused | 59 | 13 |

Kept -> refused: 56 repairs on the original papers drop the passage's symbols (those papers predate
the symbol filter, and `refilter` never applied it); 16 first answers now pass the app but fail
our prompt rules (written symbols, citation markers, image mentions), where the repair used to fix them.

**Gates on the `/7` eval export** (3,304 passages, `scripts/baseline_v7.sh`, one server at a time,
services down 17:36-19:56; `data/out/gate/v7-*.jsonl`):

| | stock | round 2 |
|---|---|---|
| first answer passes | 89.3% | 97.9% |
| accepted after repair | 97.2% | 99.6% |
| the app would speak | 97.7% | 99.8% |
| kept for style alone / rule readings | 16 / 61 | 8 / 1 |
| repair turns | 340 | 65 |

Stock's main failure is glued letters (300 first answers). Under `/7` the gate no longer separates
the models (stock clears 90% easily); the meaning check decides.

**DeepSeek reference on the new meaning-300** (`data/out/reference/deepseek-meaning300-v7*`, same
settings as before: thinking high, guidance c-scoped, the app's repair turn): 298 of 300 kept (291 first, 6
repaired, 1 kept for style; dropped: 1 written symbols, 1 repair dropping symbols). $0.163
off-peak plus a $0.0006 probe (approved). Balance read afterwards: $59.53 (billing may lag).

**Meaning baseline, new series** (`data/out/meaning/v7-baseline`, 300 passages, 4 blind Claude
judges, one per batch of 75; answers are what the app speaks):

| | correct | minor | wrong | omits | pads | natural |
|---|---|---|---|---|---|---|
| stock | 30% | 48% | 22% | 26% | 20% | 2.10 |
| round 2 | 59% | 32% | **9%** | 11% | 9% | 2.49 |
| DeepSeek | 80% | 18% | **2%** | 4% | 3% | 2.46 |

Paired wrong: stock vs r2 59 vs 19, stock vs DeepSeek 66 vs 6, r2 vs DeepSeek 23 vs 3 (all p < 0.001).
Wrong counts are consistent across the four judges (r2 5-8, DeepSeek 0-3 per batch). Not comparable
to the old series (different passages and validator): there r2 was ~13% wrong, DeepSeek ~5%. One judge
noted that two papers' text layers print ">=" as ">", and scored "at least" there as minor.

**Refused-first check under `/7`** (plan 2.4; `data/out/meaning/v7-refused-first`, 3 blind judges):
all 65 eval passages where round 2's first answer is still refused (664 under `/6`), r2's first answer vs
what the app speaks (56 repairs, 8 kept first answers, 1 rule reading). DeepSeek not included
(would need new answers).

| | correct | minor | wrong | omits | pads | natural |
|---|---|---|---|---|---|---|
| r2 first (refused) | 66% | 18% | 15% | 6% | 2% | 2.06 |
| what the app speaks | 43% | 38% | 18% | 38% | 11% | 2.46 |

Paired wrong 0 vs 2 (p = 0.5). Judges call the passages 32 "names", 26 "mixed", 7 "plain". Where
a repair still happens it still drops content (omissions 6% -> 38%), but it now touches 2% of
passages instead of 22%. The fix removed most of the loss.

Process note: two judge agents shared the session scratchpad and one overwrote the other's working
file; all seven verdict files were checked against their batches (ids, order, answer keys,
fields) and are intact. Give each judge its own scratch folder next time.

## 2026-12-01: step 3, targets rebuilt under `/7`

Re-judged logs seeded (`scripts/seed_teacher_logs.py`: same request id and still kept: 21,177 answers
reused free), then `teacher.py generate-corpus data/out/corpus-v7` asked the rest: 9,673 passages (9,486
new or changed + 175 refused under `/7`; 12 have no image and failed without a call). Thinking high,
guidance c-scoped, off-peak, 8 workers. Kept 9,528 of 9,661 answered: first 9,208, repaired 295,
first kept for style 22, repaired kept for style 3. Dropped 133: written symbols 64, mentions of image /
text layer 27, repair drops the passage's symbols 22, glued letters 13, citation marker 11, no image 12,
cut off 2, preamble 2. Cost $11.05 at peak = ~$5.5 off-peak; balance read $53.96 (was $59.38), so
$5.42 charged. Remaining DeepSeek balance: $53.96.

`teacher.py refilter` + `merge` -> `data/out/targets-train-v7.jsonl`: **30,705 targets** from 217 train
documents (29,926 first answers, 779 repairs, 70 kept for style), by prompt version of the answer
that made them: 16,984 `/6`, 9,528 `/7`, 4,193 `/5` (all judged by the `/7` tool). Repaired targets are
2.5% of the set (was ~19%).

**Hand check** of 30 rebuilt `/7` targets (10 dense first answers, 8 repairs, 6 kept for style, 6
random). Readings follow the text layer and LaTeX; subscripts, inequalities and case formulas are
right. Weaknesses: one repair invents content ("the two distance functions, psi and phi" for "psi and
phi"), two repairs add small interpretations ("Borel sigma-algebra", "with every argument equal to
i"), and a few guesses ("in situation b" for "(b):", "generalized inverse" for a superscript plus).
So the repair rows remain the weakest part of the data (777 rows); first answers are clean.
If round 5 pads more than round 2, cut them first.

`scripts/make_round5_set.py` -> `data/out/targets-round5.jsonl`: **30,703 rows**: 13,077 with a thinking
note (note made for exactly this answer; same id and target text), 16,849 plain (thinking off), 777
repair exchanges. Left out: 2 repairs of an empty first answer. Repaired targets are used only as
repair exchanges, never as first answers.

## 2026-12-01: step 4, batched path smoke test and round 5 launched

Smoke job (`rnmath-round5-smoke`, A100 80 GB, from the base, 400 sampled rows, 12 steps of 16 rows):
batch 1 x accumulation 16 vs batch 4 x 4, same rows in the same order.

| | batch 1 x 16 | batch 4 x 4 |
|---|---|---|
| mean train loss (12 steps) | 0.976 | 1.010 |
| per-step loss difference | mean -0.034, sd 0.065 (worst -0.186 at step 3) | |
| held-out loss (298 DeepSeek answers on eval docs) | 0.4069 | 0.4011 |
| seconds per step | 12.65 | 10.54 (17% faster) |
| peak memory (allocated / reserved) | 47.0 / 58.0 GiB | 70.5 / 71.1 GiB |

The batched path matches batch 1 within noise. Batch 4 left only ~9 GiB of the 80 GiB free and the
sample's longest row (3,000 tokens) is close to the cap (3,072), so round 5 runs **batch 2 x 8**
(16 rows per step, between the two tested configurations) with `expandable_segments`, for headroom
in an unattended run.

**Round 5 launched** (job `rnmath-round5`, a100-large, ~$2.50/h): from the base, 30,703 rows, 1 epoch
(~1,919 steps), lr 1e-4 cosine, LoRA r16/a32 on the text decoder (attention + MLP), thinking on for the
13,077 noted rows and off for the rest, 777 repair exchanges, held-out loss on the 298 DeepSeek answers.
Adapter pushed to the private repo `stefanj0/rnmath-round5-adapter`. Expected ~6 h, ~$15.
Bundle: private dataset `stefanj0/rnmath-round5-bundle` (rows, referenced images, code, configs).

## 2026-12-01: size probe, stock Gemma-4-26B-A4B-it vs E4B (no training)

`google/gemma-4-26B-A4B-it`: 25.8B parameters, 30 layers, 128 experts with 8 active (~4B active), vision
tower, no audio; same `Gemma4ForConditionalGeneration` and chat template as E4B. Served as
unsloth's Q8_0 GGUF (`c099eb4`, 26.9 GB) with the BF16 mmproj, one server at a time
(`scripts/probe_26b.sh`; `serve_e4b.sh` takes `MMPROJ`). Untuned.

**Gate** (3,304 eval passages): first answer passes 89.2%, accepted after repair 96.7%, the app would
speak 97.2% (kept for style 17, rule readings 37). Level with stock E4B on form (89.3 / 97.2 / 97.7).

**Meaning check, 4 systems in one blind run** (`data/out/meaning/v7-size-probe`, 300 passages, 4 judges,
each in its own scratch folder; answers are what the app speaks):

| | correct | minor | wrong | omits | pads | natural |
|---|---|---|---|---|---|---|
| stock E4B | 30% | 43% | 27% | 19% | 25% | 2.09 |
| round 2 (E4B tuned) | 54% | 32% | 14% | 13% | 13% | 2.38 |
| stock 26B-A4B (untuned) | 67% | 25% | **8%** | 5% | 8% | 2.37 |
| DeepSeek | 74% | 23% | 3% | 8% | 6% | 2.52 |

Paired wrong: stock E4B vs 26B 66 vs 9 (p < 0.001); **r2 vs 26B 37 vs 19 (p = 0.022)**; 26B vs DeepSeek
20 vs 6 (p = 0.009); r2 vs DeepSeek 36 vs 4. **The untuned 26B beats the tuned E4B** on meaning, so model
size is a real part of the remaining gap; fine-tuning the 26B should close more of it. Absolute
numbers differ from the 3-system run above (round 2 14% wrong here, 9% there): judging varies by
~5 points between runs, so compare systems within one run only. Judges flagged text layers that
print ">=" as ">" (7920235f3f, 3093adee8c), scored leniently as before.

Cost to ship: Q8 is 27 GB, Q4 ~15-16 GB (E4B Q4 ~5 GB). A product decision for the operator.

## 2026-12-02: Gemma-4-26B-A4B fine-tune: smoke passed, full run waiting for the operator

Three smoke jobs (H200, 6 steps, 200 rows, no push): (1) failed on the chat-template prefix check: the
26B repo's template (2026-07) ends a thinking-off generation prompt with an empty thought channel
(`<|channel>thought\n<channel|>`) that it omits when rendering the assistant turn; `train_vlm.encode`
now builds the text as prompt + reply in that case (E4B's template is unaffected; both encode 160 real
rows correctly: loss region = reply + end of turn). (2) loaded; Unsloth put LoRA on attention + dense MLP +
the fused experts (494,376,960 trainable params in 530 tensors, ~14x E4B), which the E4B-specific guard
refused. (3) `[lora] extra_allowed_regex` allows experts explicitly (vision still refused; `expected_trainable`
is config-driven): trains, loss 1.56 -> ~0.9-1.1 over 6 steps, **72.6 GiB peak** (batch 1), step 1 = 77 s
(warm-up), then ~9.4 s per 16 rows, the same speed as E4B on the A100.

Full run, not launched: `config/train-26b.toml` = round 5's rows, lr 1e-4 cosine, 1 epoch, batch 1 x 16,
LoRA r16/a32 on attention + dense MLP + experts, H200 (~$5/h): est. 1,905 steps x 9.4 s = 5 h + ~1 h
setup/eval/upload = ~$30-35, adapter to private repo `stefanj0/rnmath-26b-adapter`. The launch was
refused by the harness's permission check (a spend of this size), so it waits for the operator.
Command: see the "26B" entry in the experiment log's note below. Merging fused-expert LoRA and GGUF
conversion are untested.

## 2026-12-02: round 5 (E4B, from the base, `/7` data) trained, gated and judged

**Training** (HF Jobs, a100-large, job `rnmath-round5`, `config/train-round5.toml`): from the base,
30,479 of 30,703 rows (224 over 3,072 tokens dropped), batch 2 x 8, lr 1e-4 cosine, 1 epoch = 1,905
steps at ~8.5 s (4 h 32 min, ~$11), peak 47.4 GiB allocated. Train loss 0.312 (mean; 1.23 at step 1,
~0.27 by step 1,500), held-out loss 0.1717 on DeepSeek's 298 answers on eval documents. Adapter
`stefanj0/rnmath-round5-adapter` (private). Merged and converted with `merge_and_gguf.sh`: Q8_0
7.97 GB, embedded chat template identical to stock's.

**Gate** (`scripts/gate_r5_v7.sh`, 3,304 eval passages, thinking off): first answer 97.9%, accepted after
repair 99.5%, the app would speak 99.9% (kept for style 14, rule readings 1; repair turns 68). Round 2:
97.9 / 99.6 / 99.8; stock 89.3 / 97.2 / 97.7. Thinking on (300 meaning passages): 97.7 / 99.3 / 100.0; median
first answer 117 tokens vs 49 (thinking median 36 words).

**Meaning check** (`data/out/meaning/v7-r5`, 300 passages, 4 blind judges, own scratch folders, files
validated; answers are what the app speaks):

| | correct | minor | wrong | omits | pads | natural |
|---|---|---|---|---|---|---|
| stock E4B | 33% | 45% | 22% | 20% | 23% | 2.21 |
| round 2 | 56% | 33% | 11% | 11% | 10% | 2.52 |
| **round 5** | **69%** | 23% | **8%** | **2%** | **3%** | **2.55** |
| DeepSeek | 79% | 17% | 4% | 2% | 4% | 2.63 |

Paired wrong: r2 vs r5 21 vs 12 (p = 0.163, a trend), r5 vs DeepSeek 16 vs 4 (p = 0.012), stock vs r5 58 vs 14.
Round 5 is at least as good as round 2 on every measure; the large gains are in omissions (11% -> 2%, level with
DeepSeek), padding (10% -> 3%) and "correct" (56% -> 69%). The wrong-count gain is not significant on 300
passages. Judging varies ~3-5 points between runs (r2: 14%, 9%, 11% wrong in three runs), so only
within-run comparisons count. Round 5's first-answer failures are mostly "mostly reads notation" (54).

**Thinking on vs off** (`data/out/meaning/v7-r5think`, same 300 passages, 4 blind judges, own scratch folders,
files validated; systems r2, r5 thinking off, r5 thinking on, DeepSeek):

| | correct | minor | wrong | omits | pads | natural |
|---|---|---|---|---|---|---|
| round 2 | 50% | 34% | 15% | 12% | 12% | 2.48 |
| round 5, thinking off | 61% | 28% | 9% | 3% | 3% | 2.51 |
| round 5, thinking on | 60% | 29% | 9% | 3% | 3% | 2.47 |
| DeepSeek | 70% | 26% | 3% | 4% | 7% | 2.52 |

Paired wrong: r5 vs r5think **14 vs 14 (p = 1.0)**; r2 vs r5 29 vs 12 (p = 0.012); r2 vs r5think 34 vs 17
(p = 0.024); r5 vs DeepSeek 25 vs 7 (p = 0.002). **Decision (plan 5.3): ship thinking off.** Thinking on
gives no gain in meaning or naturalness and costs 2.3x the generated tokens (median 117 vs 50 per first
answer, p90 220 vs 112). The model keeps the ability (trained on 13,077 noted rows) at no cost to the off mode.
Round 5 beats round 2 in both runs of the same 300 passages (21 vs 12, p = 0.16 in the first; 29 vs 12,
p = 0.012 in this one). The two runs share passages and answers, so they are not independent evidence,
but the direction agrees; round 2 itself moves 11% -> 15% wrong between judge runs.

## 2026-12-02: round 5 as Q4_K_M with an importance matrix (plan step 6.1)

`scripts/make_calib.py` renders 1,300 seeded training conversations (text only, 7.4 MB) with the chat template;
`scripts/quant_r5.sh`: `llama-imatrix -c 2048 --chunks 150` on the BF16 GGUF (15 min, PPL 10.2 on the calibration
text), `llama-quantize Q4_K_M --imatrix` -> `gemma-4-E4B-it-rnmath-r5-Q4_K_M-imat.gguf` **5.30 GB** (Q8_0 7.97 GB).
Gate on the 300 meaning passages: the app would speak 100.0% (kept for style 2, rule readings 0).

**Meaning check, Q8 vs Q4** (`data/out/meaning/v7-r5q4`, 300 passages, 4 blind judges, own scratch folders, files
validated; with r2 and DeepSeek):

| | correct | minor | wrong | omits | pads | natural |
|---|---|---|---|---|---|---|
| round 2 (Q8) | 57% | 30% | 13% | 10% | 11% | 2.46 |
| round 5 Q8_0 | 68% | 23% | 9% | 3% | 2% | 2.50 |
| round 5 Q4_K_M | 71% | 19% | 10% | 3% | 2% | 2.50 |
| DeepSeek | 77% | 21% | 2% | 4% | 7% | 2.53 |

Paired wrong: r5 vs r5q4 5 vs 8 (p = 0.58), r2 vs r5 24 vs 12 (p = 0.065), r2 vs r5q4 24 vs 15 (p = 0.20), r5 vs DeepSeek
27 vs 6. **Decision (plan 6.1): Q4_K_M ships** (not significantly worse than Q8, 34% smaller). Third judged run of
the same 300 passages: r2 vs r5 wrong 21/12 (p = 0.16), 29/12 (p = 0.012), 24/12 (p = 0.065): consistently in
round 5's favour, 11-15% -> 8-9% wrong, omissions 10-12% -> 3%.

Ops note: `restore_servers.sh` refused to restart the llama services after `quant_r5.sh` because its GPU-job
check matched one of this session's own shell wrappers (a command line containing "imatrix"); GTT was
0.2 GiB and no real job ran, so `CHECK_GPU=0 bash restore_servers.sh` was used. The check can misfire on any
command line that mentions "imatrix", "merge" or similar.

## 2026-12-02: Gemma-4-26B-A4B full fine-tune launched (operator approved, $100 of HF credit added)

Code review before launch: bundle repo files (`run.sh`, `train_unsloth.py`, `train_vlm.py`, `train-26b.toml`,
`prompt.py`) byte-identical to the repo; config = the smoke-tested one (batch 1 x 16, lr 1e-4 cosine, 1 epoch,
LoRA r16/a32 on attention + dense MLP + fused experts, 72.6 GiB peak in the smoke); the 26B chat-template fix is in
`encode`; merge path (`scripts/merge_lora.py`: PEFT 0.21 `PeftModel` + `merge_and_unload`, fails on leftover LoRA
keys) is generic but untested on expert LoRA, so a 6-step smoke adapter is pushed in parallel
(`stefanj0/rnmath-26b-smoke-adapter`, ~$1) to test merge + GGUF while the main run trains.

Jobs (h200, ~$5/h): `rnmath-26b` (full, `stefanj0/rnmath-26b-adapter`, timeout 24 h, est. ~6 h = ~$30-35) and
`rnmath-26b-smoke-push`. Base downloaded locally (`artifacts/base/gemma-4-26B-A4B-it`, rev 4d7ae49) for the merge.

## 2026-12-02: Gemma-4-E2B-it added to the size range (operator's request)

To cover the small end of local users and read the effect of model size: E2B (dense, 5.1B parameters with
per-layer embeddings, 35 layers, vision + audio towers; same chat template as E4B's base) trained on the same
round 5 rows with the same recipe (`config/train-e2b.toml`; batch 2 x 8, lr 1e-4, 1 epoch, expected ~$7-10 on an
A100). Encoding checked on 160 real rows with the E2B processor (plain, thinking, repair: all correct). Smoke
job `rnmath-e2b-smoke` (8 steps, pushes `stefanj0/rnmath-e2b-smoke-adapter`) first; stock E2B Q8_0 GGUF and its
mmproj (`unsloth/gemma-4-E2B-it-GGUF` @ 0314792) for the stock baseline; E2B base downloaded locally for the merge.
Planned comparison (max 4 systems per meaning run, E4B round 5 as the anchor): stock E2B, tuned E2B, tuned E4B,
DeepSeek; then tuned 26B against tuned E4B and DeepSeek.

**26B merge test on the smoke adapter** (`scripts/merge_test.sh`, services down 08:58-09:01 and restored by the
script's trap, 3 active afterwards): PEFT 0.21 `merge_lora.py` merged the fused-expert LoRA in 2 min (no leftover
LoRA keys, key set unchanged), and `convert_hf_to_gguf.py` made a 50.5 GB BF16 GGUF in 1.5 min. The adapter's
config carries two keys PEFT 0.21 ignores with a warning, `lora_B_layout` and `unsloth_fused_expert_lora`; read in
unsloth_zoo (`moe_utils.py`), `rank_major` is PEFT's own packing ("PEFT's, and therefore everyone's"), so stock
PEFT pairs the experts correctly; `grouped_by_expert` is the legacy/override layout and is not what these runs wrote.
The real check stays end to end: the merged 26B's gate and meaning check (a scrambled merge would collapse).

**E2B smoke** (`rnmath-e2b-smoke`, A100, 8 steps, 400 rows): 24,158,208 trainable params (E4B 34.9M), loss 2.08 ->
1.49, peak 28.2 GiB. Full E2B run `rnmath-e2b` launched 08:57 (`config/train-e2b.toml`, a100-large, adapter
`stefanj0/rnmath-e2b-adapter`).

## 2026-12-02: Gemma-4-26B-A4B fine-tuned (round 5 recipe): result

**Training** (`rnmath-26b`, H200, `config/train-26b.toml`): 1,905 steps at 7.2-8 s, 3 h 57 min (~$20), batch 1 x 16, lr 1e-4 cosine,
LoRA r16 on attention + dense MLP + the fused experts (~494M trainable), train loss 0.266 (E4B 0.312), held-out loss
0.1533 (E4B 0.1717), peak 85.5 GiB allocated (105 GiB reserved). Merge (PEFT 0.21 `merge_lora.py`, `rank_major`
expert layout = PEFT's own): 2 min, no leftover LoRA keys; BF16 GGUF 50.5 GB, Q8_0 26.86 GB (embedded template = Google's
canonical; differs from unsloth's stock GGUF only in a header comment and tool-call string args). Scripts:
`merge_test.sh`, `gate_size.sh`.

**Gate** (300 meaning passages, thinking off): first answer 98.0%, accepted after repair 99.7%, the app would speak
100.0% (kept for style 1); median first answer 49 tokens (same as E4B).

**Meaning check, one blind run** (`data/out/meaning/v7-size-26b`, 300 passages, 4 judges with own scratch folders, files
validated; answers are what the app speaks):

| | correct | minor | wrong | omits | pads | natural |
|---|---|---|---|---|---|---|
| E4B round 5 (Q8) | 63% | 25% | 11% | 2% | 2% | 2.52 |
| stock 26B-A4B (Q8) | 65% | 28% | 7% | 4% | 9% | 2.44 |
| **tuned 26B-A4B (Q8)** | **71%** | 25% | **3%** | 3% | 3% | **2.58** |
| DeepSeek | 75% | 22% | 2% | 3% | 6% | 2.61 |

Paired wrong: E4B r5 vs tuned 26B **28 vs 5 (p < 0.001)**; stock vs tuned 26B 18 vs 6 (p = 0.023); **tuned 26B vs DeepSeek
9 vs 5 (p = 0.42, not distinguishable)**; E4B r5 vs DeepSeek 32 vs 5. **Model size is the main remaining lever:** the same
data and recipe take the error rate from 11% (E4B) to 3% (26B) in one run, level with the teacher; tuning still helps at 26B
(padding 9% -> 3%, wrong 7% -> 3%). In this run E4B r5 scores 11% wrong (8-10% in earlier runs): compare inside a run only.
Cost of the size: Q8 26.9 GB (Q4_K_M would be ~15-16 GB) vs E4B Q4_K_M 5.3 GB.

**26B Q4_K_M: a calibration-text trap (resolved).** `llama-imatrix` on the tuned 26B reported perplexity 130-157 on
`calib-r5.txt` (E4B 6.4 on the same text), from the BF16 and from the Q8_0 file. `scripts/ppl_probe.sh` (8 chunks): stock 26B 61,
tuned 26B 98. Cause: the text was rendered with E4B's chat template, which has no empty thought channel
(`<|channel>thought\n<channel|>`) after `<|turn>model`; the 26B's template adds it to the generation prompt and training
learned the reply after it, so every reply began with a very unlikely token and the numbers were inflated. With the text
rendered by the 26B template (`make_calib.py ... 1300 <26B tokenizer dir>` -> `calib-r5-26b.txt`): stock 26B **9.2**, tuned 26B
**8.3** (E4B r5 6.4). The model and the merge were fine; `quant_size.sh` refuses to quantise when the calibration perplexity is
over 30. Lesson: render calibration (and any text a template-sensitive model sees) with the model's own template.
Ops: my first `pkill -f llama-imatrix` matched my own shell commands and killed them; stray processes are now killed by exact pid.

**26B as Q4_K_M** (`scripts/quant_size.sh`, imatrix on 1,300 training conversations rendered with the 26B template, `-c 2048
--chunks 100` from the Q8 file, calibration PPL 8.34; Q4_K_M from BF16): **16.80 GB** (Q8 26.86 GB). Gate (300 passages): first
answer 98.0%, accepted after repair 99.0%, the app would speak 100.0% (kept for style 3); median 50 tokens per answer.

Meaning check C (`data/out/meaning/v7-size-26b-q4`, 300 passages, 4 blind judges with own scratch folders, files validated):

| | correct | minor | wrong | omits | pads | natural | size |
|---|---|---|---|---|---|---|---|
| E4B round 5 (Q8) | 66% | 23% | 11% | 3% | 4% | 2.62 | 8.0 GB |
| tuned 26B Q8_0 | 75% | 22% | 3% | 2% | 4% | 2.69 | 26.9 GB |
| **tuned 26B Q4_K_M** | **75%** | 22% | **3%** | 2% | 3% | **2.67** | **16.8 GB** |
| DeepSeek | 72% | 25% | 3% | 4% | 5% | 2.62 | API |

Paired wrong: Q8 vs Q4 **2 vs 3 (p = 1.0)**; E4B r5 vs 26B Q4 29 vs 7 (p < 0.001); 26B Q4 vs DeepSeek 9 vs 7 (p = 0.80).
**The 26B ships as Q4_K_M with no measurable loss** (this run's judges put DeepSeek at 3% wrong, so the 26B is level with the
teacher on meaning). Footprint 16.8 GB vs the E4B's 5.3 GB: the choice between them is a product decision about the
listener's machine; the E4B Q4_K_M remains the small option, E2B (running) the smallest.

## 2026-12-02: speculative decoding for bulk conversion (operator's question)

Question: would a drafter speed up converting whole documents to audio? Tools: llama.cpp `e574a17b0` (2026-11-15) has `--spec-type
draft-simple | draft-mtp | ngram-simple | ngram-mod | ...`; Google publishes official Gemma 4 "assistant" drafters
(`google/gemma-4-{E2B,E4B,26B-A4B,12B,31B}-it-assistant`, Apache-2.0, ~78M parameters for E2B/E4B, 420M for the 26B-A4B);
our converter does not know that architecture, so Unsloth's ready-made MTP GGUFs were used
(`unsloth/gemma-4-*-GGUF/MTP/mtp-*-Q8_0.gguf`: 98 MB for E4B, 462 MB for the 26B).

**Caveat (operator): llama.cpp issue #25618** ("Speculative decoding (draft-mtp / draft-dspark): greedy output diverges from vanilla on
quantized targets", open, `bug-unconfirmed`): speculation can change greedy wording because verifying several drafted tokens runs other
kernels than decoding one (batch non-invariance), seen on Vulkan, CUDA, Metal, ROCm and CPU, with Gemma 4 MTP and the 26B MoE; ngram modes are
reported lossless; the same thread shows `-ub` and prompt-cache hits change greedy output without any speculation. So identity with
the baseline is NOT the test: `scripts/spec_bench.py` still prints it, `scripts/spec_quality.py` scores validator acceptance, word
similarity and length, and a blind pair judgement covers the differing answers.

`scripts/spec_bench.sh` (services down, restored by trap): the app's real requests for 100 meaning passages at temperature 0 on the
tuned E4B Q8_0, 1 and 4 concurrent requests (server `--parallel 4`), Vulkan GPU:

| mode | 1 request: tok/s | 4 concurrent: tok/s overall | validator accepts / speaks | similarity to baseline |
|---|---|---|---|---|
| no speculation | 26.9 | 47.5 | 97% / 100% | 1.000 |
| ngram-mod | 26.9 | 52.1 | 97% / 100% | 1.000 / 0.998 |
| ngram-simple | 27.6 | 46.3 | 97% / 100% | 1.000 / 0.998 |
| **draft-mtp (Google MTP)** | **41.4 (1.54x)** | **54.1 (+14%)** | 97% / 100% | 0.997 / 0.998 |
| draft-simple, stock E2B Q8 | 27.0 | 47.0 | not started | llama.cpp: "target and draft vocabs are not compatible" |

Findings: (1) only MTP speeds up a single stream (1.54x; acceptance ~40-60%, mean 2-3 tokens per step); ngram modes never engaged
(acceptance 4-13%: narrations share few exact token runs with the text layer), and the E2B draft model is refused by this build
(its output is the baseline's, not a measurement). (2) For bulk conversion the first lever is concurrency, not a drafter:
4 requests give 1.77x the throughput of 1, and MTP adds only +14% on top of that. (3) MTP changed 8/100 answers at one request
(7/100 at four); at four requests even ngram and the non-started draft differ on 5-6/100, i.e. the identity noise floor at 4 slots is
~5%. On every quality measure the MTP answers match the baseline (97% accepted, 100% speakable, same length, similarity 0.997).

Blind pair judgement of the 8 answers where MTP differed from the baseline (`data/out/meaning/v7-spec-pairs`, one judge, 8 passages, file
validated): **fidelity identical on all 8** (best = tie on every passage); the pairs differ in wording only ("two to the t prime" vs
"2 to the t prime", "the same double integral" vs the full expression repeated; naturalness at most one point apart). The wording
changes #25618 predicts are neutral for this task here; 8 pairs show no loss, not that none could occur.

## 2026-12-02: Gemma-4-E2B-it fine-tuned (round 5 recipe)

`rnmath-e2b` (a100-large, `config/train-e2b.toml`, batch 2 x 8, lr 1e-4, 1 epoch, 1,905 steps at ~6.7 s, ~3 h 35 min plus ~35 min of
pre-pass and upload, ~$10): trainable 24,158,208 params, train loss **0.367**, held-out loss **0.1962**, peak 41.6 GiB allocated.
Losses by size (train / held-out): E2B 0.367 / 0.196, E4B 0.312 / 0.172, 26B-A4B 0.266 / 0.153. Merge 16 s, BF16 GGUF 9.27 GB, Q8_0 4.95 GB
(stock E2B Q8_0 4.97 GB); embedded chat template identical to the stock E2B GGUF's. Gates of tuned and stock E2B on the 300 meaning
passages and the anchored meaning check follow.

### E2B results (300 held-out passages, thinking off, Q8_0)

Form gate (app validator + prompt rules): tuned E2B speaks 100.0% (2 kept for style alone, 0 rule readings); stock E2B 91.3% (25 rule
readings). Unlike E4B, the gate separates stock from tuned at this size.

Blind meaning run `v7-size-e2b` (4 judges, own scratch folders, verdict files validated; compare inside this run only):

| system | correct | minor | wrong | omits | pads | natural | words vs DeepSeek |
|---|---|---|---|---|---|---|---|
| stock E2B | 31% | 29% | 41% | 18% | 15% | 1.90 | 0.95 |
| **tuned E2B** | 60% | 29% | **11%** | 6% | 3% | 2.52 | 1.00 |
| round 5 (E4B) | 62% | 29% | 8% | 6% | 3% | 2.55 | 1.00 |
| DeepSeek | 71% | 26% | 2% | 7% | 5% | 2.64 | 1.00 |

Paired exact sign tests on "wrong": stock vs tuned E2B 103 vs 14 (p < 0.001); tuned E2B vs E4B r5 19 vs 11 (p = 0.20, not separable);
tuned E2B vs DeepSeek 28 vs 2 (p < 0.001); r5 vs DeepSeek 22 vs 4 (p = 0.001). Tuning takes E2B from 41% to 11% wrong; the E2B-to-E4B
step costs about 3 points (not significant at n = 300), the E4B-to-26B step about 5 more (26B 3%, other run). Judges' per-batch wrong counts for
tuned E2B: 12 / 9 / 8 / 4. Caveat: one judge per passage; numbers move 3-6 points between judge runs.

### E2B Q4_K_M (3.42 GB)

`scripts/quant_size.sh` with 100 imatrix chunks on `calib-r5.txt` (E2B template): calibration PPL 13.2 (guard < 30), 3,416,114,464 bytes. Form gate:
100.0% (4 kept for style alone, 0 rule readings). Blind run `v7-size-e2b-q4` (a fresh judge run, so levels differ from `v7-size-e2b`):

| system | correct | wrong | omits | pads | natural |
|---|---|---|---|---|---|
| tuned E2B Q8_0 | 63% | 12% | 3% | 3% | 2.24 |
| **tuned E2B Q4_K_M** | 61% | **13%** | 2% | 2% | 2.27 |
| round 5 (E4B Q8_0) | 67% | 9% | 2% | 2% | 2.30 |
| DeepSeek | 80% | 4% | 2% | 3% | 2.33 |

Q8 vs Q4 "wrong": 10 vs 13 passages, p = 0.68 (no loss shown). E2B Q4 vs E4B r5: 28 vs 16, p = 0.10 (E4B ahead by 4 points, borderline).
Q4_K_M is the E2B to ship: 3.4 GB.

## 2026-12-02: more speed measurements (`scripts/spec_more.sh`, n = 100 real requests, temperature 0, services down)

| setup | base | MTP | MTP vs base |
|---|---|---|---|
| tuned E4B Q8, GPU, 8 workers | 54.1 tok/s | 57.9 tok/s | +7%, 95/100 identical |
| tuned E4B Q8, GPU, 16 workers | 55.4 tok/s | 61.6 tok/s | +11%, 95/100 identical |
| tuned E4B Q4_K_M, CPU only, 1 worker (n = 30) | 18.5 tok/s | 23.3 tok/s | 1.26x, 29/30 identical |
| tuned 26B Q4_K_M, GPU, 1 worker | 26.0 tok/s | 30.6 tok/s | 1.18x, 95/100 identical |
| tuned 26B Q4_K_M, GPU, 4 workers | 32.8 tok/s | 32.9 tok/s | none, 89/100 identical |

Concurrency saturates the GPU at 4 requests for E4B (54-55 tok/s at 8 and 16 workers; per-request speed falls to 3.7 tok/s at 16), so
more workers than ~4-8 only add latency. MTP is worth most for a single stream, also on CPU. The first 8/16-worker try failed with HTTP 400
(`--parallel 16` at ctx 32768 leaves 2,048 tokens per slot, too little for the page images); re-run at ctx 131072 (files of the failed try in
`data/out/spec/first-try/`). Differing answers are #25618 wording differences (see the pair judgement above).

## Size table (300 held-out passages; "wrong" from blind runs, compare inside a run only)

| model | stock wrong | tuned wrong | stock / tuned form gate | tuned Q8_0 | tuned Q4_K_M | held-out loss |
|---|---|---|---|---|---|---|
| Gemma-4-E2B | 41% | 11-12% | 91.3% / 100% | 4.95 GB | **3.42 GB** (13%) | 0.196 |
| Gemma-4-E4B | 22-27% | 8-10% | 97.7% / 99.9% | 7.97 GB | **5.30 GB** (10%) | 0.172 |
| Gemma-4-26B-A4B | 8% | 3% | 97.2% / 100% | 26.9 GB | **16.8 GB** (3%) | 0.153 |
| DeepSeek (teacher) | | 2-4% | | API | | |

Each step up in size roughly halves the remaining errors beyond E2B-to-E4B (E2B vs E4B p = 0.10-0.20, E4B vs 26B p < 0.001). Q4_K_M with an
importance matrix costs nothing measurable at any size. Recommendation: **E2B Q4_K_M (3.4 GB)** when memory is tight, **E4B Q4_K_M (5.3 GB)**
as the default, **26B-A4B Q4_K_M (16.8 GB)** where 16+ GB are free and accuracy matters most (level with DeepSeek, ~26 tok/s here). Caveat:
the narrator also needs layout analysis, OCR and TTS, so running the whole app locally may be out of reach for many users; the models are
meant to be published on Hugging Face (Gemma 4 licence terms apply to the derivatives; corpus CC BY / CC BY-SA).

## 2026-12-02: housekeeping (plan step 6.4)

Operator's decisions: keep the HF bundle repo (`stefanj0/rnmath-round5-bundle`); delete old checkpoints; one model profile; release adapters and GGUFs of
all three sizes under `stefanj0`, no datasets, recipe included. Deleted under `artifacts/` (about 257 GB): adapters of round 1, 2, 3, think1
and all smoke runs, merged trees of those and of the 26B smoke, GGUFs of round 1, 2, 3, think1 and the 26B smoke, the `.partial-bad` file.
Kept: adapters and GGUFs (BF16, Q8_0, Q4_K_M) of round 5, E2B and 26B, their merged trees, the bases, `app-tool` (and `app-tool.prev`), the
bundle in `artifacts/hfjob`. Scripts for old rounds (`after_round2.sh`, `round3_v6.sh`) now point at deleted files and are history only.
Model specifics are in `config/models.toml` (read with `scripts/model_profile.py NAME KEY`). Private HF repos of old rounds were not touched.

## 2026-12-03: released and cleaned up on the Hub

Public (Apache-2.0): `stefanj0/rail-narrator-math-{e2b,e4b,26b-a4b}` (LoRA adapters) and `...-GGUF` (Q4_K_M, Q8_0, mmproj), each with a card (exact
`math-interpret/7` request, results, limits, provenance) and `RECIPE.md`; GitHub repo made public. No datasets published. Deleted at the operator's
request: the private `rnmath-{think1,round5,26b-smoke,e2b-smoke,26b,e2b}-adapter` repos and `rnmath-think1-bundle`. Kept: the private
`rnmath-round5-bundle` dataset (the training rows + images). `config/models.toml` `adapter_repo` now names the public repos. Local adapters are kept.

## 2026-12-09/10: round 6, retrained for `math-interpret/8` (rail-narrator fe51b89, v0.1.18)

Why: the app's prompt moved to `/8` (casual listener with the page at hand; leave out counting subscripts and sum limits; keep a symbol's name
once; at most 1.5x a reading of the notation; a symbol read with more than two marks is a style problem). Every `/7` target was off-contract.
Operator: Heron layout, E4B only.

- **Tool and contract.** The installed tool (built after fe51b89) is pinned in `artifacts/app-tool` (`/7` build moved to `app-tool.v7`).
  `prompt.py` takes the system text from the tool's `prompt` output; `repair_request` has the new marks clause; tests 37 pass.
  `symbols.py`: a symbol counts as kept when the repair says its bare base letter ("x" for "x sub t"), which `/8` asks for.
- **Export** (Heron, `corpus-v8`): 34,150 passages (v7: 34,154; four equations fewer, all in train documents). The 3,304 eval passages are
  identical to `corpus-v7` (`compare_exports.py`), so the held-out set and meaning-300 ids carry over.
- **Teacher** (`deepseek-flash`, thinking high, `config/teacher-guidance/d-v8.md` = c-scoped minus its "keep sub" and multi-index lines, the
  app's one repair turn). Pilot on 298 held-out passages: 296 kept, $0.19 off-peak. Full run: 30,496 kept rows from 217 train documents
  (29,082 first answers, 1,361 repairs, 53 kept for style alone); about $26 (balance $53.48 -> about $27), roughly $0.0012 a passage at peak and
  half that off-peak. `/8` answers: median 189 characters (v7 197), "sub" 0.7 per answer (v7 2.6).
- **Training set** `targets-round6.jsonl` (30,495 rows, plain + repair exchanges, no thinking notes: `make_round5_set.py --no-notes`);
  29,237 fit in 3,072 tokens. Config `train-round6.toml` (round 5's recipe). HF Jobs a100-large, 1,828 steps, 5 h 37 min (~11 s/step; round 5
  was 8.5), about $14. Final train loss 0.38, held-out loss 0.396 (not comparable with round 5's 0.172: other targets and eval set).
  Two false starts (~$1.50): (1) pip took a newer `unsloth_zoo` than round 5 had (released Dec 4-8) and it crashed on Gemma-4's per-layer
  `head_dim`; `hfjob_run.sh` now pins `unsloth_zoo==2026.11.13`. (2) HF Jobs kills a job after its default run time: **always pass
  `--timeout`** (the earlier jobs had it; `docs/recipe.md` now shows it).
- **Merge and quant** (`after_r6.sh`): BF16, Q8_0 (7.97 GB), importance matrix on `/8` training conversations, Q4_K_M 5.30 GB.
- **Form gate under `/8`** (the app's validator + prompt rules): it separates the models now.

| model | passages | first answer passes | app would speak |
|---|---|---|---|
| stock E4B Q8_0 | 300 | 82.3% | 96.3% |
| round 5 Q4_K_M (the `/7` model) | 300 | 95.3% | 100% |
| round 6 Q8_0 | 300 | 97.3% | 100% |
| round 6 Q4_K_M | 3,304 | 97.2% | 99.7% (31 kept for style, 3 rule readings) |

- **Blind meaning check** (`data/out/meaning/v8-r6`, 298 passages, four judges, one per batch, rubric `eval/meaning_judge_v8.md`: the `/7`
  rubric counted a left-out index as an omission, which contradicts `/8`; DeepSeek has no answer for 2 of the 300 ids, so those are out):

| | correct | minor | wrong | omits | pads | natural | long | words vs DeepSeek |
|---|---|---|---|---|---|---|---|---|
| stock | 41% | 40% | 19% | 30% | 22% | 2.30 | 6% | 1.04 |
| round 5 | 80% | 14% | 6% | 4% | 2% | 2.22 | 12% | 1.11 |
| round 6 | 58% | 33% | 9% | 16% | 14% | 2.58 | 4% | 1.00 |
| DeepSeek | 64% | 31% | 4% | 18% | 18% | 2.77 | 3% | 1.00 |

  Paired "wrong": r5 vs r6 10 vs 21 (p = 0.071), r6 vs DeepSeek 26 vs 10 (p = 0.011), stock vs r6 46 vs 16 (p < 0.001). Judges' "best on meaning":
  tie 129, DeepSeek 66, r5 62, r6 23, stock 18. Wrong counts per judge batch disagree by up to 2x (r6: 10, 6, 5, 7).
  **Reading:** round 6 writes what `/8` asks for (as short and natural as the teacher, 4% long against r5's 12%) and is far better than stock, but its
  meaning is not better than round 5's and may be worse (9% wrong vs 6%, p = 0.07), and clearly worse than DeepSeek's. Its extra errors are mostly
  what `/8` invites: an index treated as counting that was part of the name ("d_H(K'_n, L')" read "K and L", a tautology), a matrix described by
  its shape with its entries lost, "the entire real line" for [-inf, inf]. Round 5 reads more out and so omits less (4% vs 16%; DeepSeek omits 18%
  under this rubric, so omission rate mostly measures how much the rubric tolerates summarising). Not decided: which of the two to ship.

**Round 6 error analysis** (no new spend; the 28 passages judged "wrong" for round 6, the judges' stated reasons, read by hand):
about 10 are plain misreads of notation (U hat read "U tilde", a reversed relation, a club symbol as a star, a garbled fraction, a wrong time
difference), about 10 are invented or loose paraphrase where the model described the form and added a meaning the passage does not state
("oracle", "online estimate", "estimate of the true conditional distribution", "beta star times the log of x"), about 7 are `/8` doing what it
asks (a power, phi one, or an n and a zero dropped, one making the Hausdorff sentence a tautology). Not the repair turn: 1 of the 28 had a repaired
answer (6 of 298 are repaired). Not the length alone: round 6 uses 0.94x round 5's words overall and 0.82x on the passages where only round 6
was wrong. The excess is spread evenly: short passages (<= 20 tokens) 4.8% / 7.6% / 3.8% wrong for round 5 / round 6 / DeepSeek, longer ones
6.2% / 10.4% / 4.1%. Three of four judge batches put round 6 above round 5 in wrong counts (10 v 5, 6 v 3, 7 v 2; one reverse, 5 v 7).
**Reading:** round 6's accuracy is about where earlier E4B rounds were against the teacher (8-10% vs 2-4%); `/8` asks a small model to
paraphrase and abbreviate, which it does less safely than reading notation out (round 5 did that, and is still as accurate as before under `/8`).
So `/8` trades some accuracy for a more listenable answer (naturalness 2.58 vs 2.22, too long 4% vs 12%). The 26B size (3% wrong under `/7`) is the
tested way to close the gap; not run for `/8`.


### 26B-A4B for `/8` (round 6, 2026-12-10)

HF Jobs h200 (job `6b1a304d27757469b971a6f1`), `config/train-26b-round6.toml` (round 5's 26B recipe, `/8` targets), held-out loss 0.3475 (other targets than
round 5's 0.153). `after_r6_26b.sh`: PEFT merge (fused-expert layout), BF16, Q8_0 (26.86 GB), imatrix from the Q8_0 (the BF16 misbehaves on this GPU),
Q4_K_M from the BF16 (16.80 GB; `llama-quantize` refuses to requantize from Q8_0, which broke the first attempt). Calibration PPL on the `/8` text is
23.4 for the tuned model; a probe on the same text: stock 26B 90.1, the `/7` 26B 38.8, round 6 26B 39.0, so the merge is as healthy as the `/7` one
and the high value belongs to the `/8` text.

Form gate (300 meaning passages, the app's validator): round 6 26B Q4_K_M first answer 98.3%, the app would speak 99.7%; stock 26B Q8_0 91.0% / 98.0%.

Blind meaning check (`data/out/meaning/v8-26b`, 298 passages, four judges, `eval/meaning_judge_v8.md`; compare inside this run only):

| | correct | minor | wrong | omits | pads | natural | long | words vs DeepSeek |
|---|---|---|---|---|---|---|---|---|
| stock 26B | 54% | 36% | 10% | 14% | 18% | 2.41 | 8% | 1.04 |
| E4B round 6 | 58% | 29% | 12% | 8% | 7% | 2.43 | 6% | 1.00 |
| 26B round 6 | 67% | 28% | 4% | 11% | 8% | 2.63 | 2% | 1.00 |
| DeepSeek | 73% | 24% | 3% | 9% | 9% | 2.60 | 4% | 1.00 |

Paired "wrong": 26B r6 vs stock 6 vs 22 (p = 0.004), vs E4B r6 6 vs 29 (p < 0.001), vs DeepSeek 10 vs 6 (p = 0.45, level). Judges' best: tie 160,
DeepSeek 61, E4B r6 30, 26B r6 27, stock 20. **Reading:** the 26B closes the gap that `/8` opened for the E4B: level with the teacher on wrong
readings, as short and more natural. (This run's E4B scores 12% wrong against 9% in the earlier run: judges differ between runs; only compare inside one.)
Not uploaded (needs the operator's approval); card draft in `artifacts/release-r6-26b`.

### 26B round 6 vs DeepSeek: where the errors are (2026-12-10, no new spend)

13 "wrong" for the 26B against 9 for DeepSeek on 298 passages (p = 0.45); only 3 are wrong for both. The 26B's 10 own errors: 4 misread notation
(H^n_rho as "rho-th iteration", R^d x R^m as "plus", a dropped minus sign and ">" as "at least", a contrast merged), 3 context borrowed or invented
(P read as "perimeter", an imported claim, "times phi one"), 3 over-committed literal readings of dense display equations (an absolute value on
the wrong side, a lost Pi(dr) weighting, a lost 1/n), where DeepSeek describes the structure and is rated "minor". DeepSeek's own errors are local
slips (a prime read as "zero", an inverted p_min, invented words). Seven of the 13 come from three papers with garbled text layers.

**Formula LaTeX does not explain it.** 102 of 298 passages carry the formula model's LaTeX (34%, mostly display equations). Wrong rate with / without:
26B 5.9% / 3.6%, DeepSeek 4.9% / 2.0%, E4B 14.7% / 10.7%, none significant (Fisher p 0.28-0.38). In 6 of the 13 the correct LaTeX was in the prompt
(`- \mathrm{div} b_n` with its minus; `y E_i x_i`; `\frac{1}{n^2}`) and the model misread it anyway. These are reading failures, not missing input.
Training rows: 11,176 of 30,495 had LaTeX.

**Recommendations** (none run; each needs new teacher spend or training, so each needs the operator's go-ahead):
1. Teacher guidance for dense or garbled passages: prefer a structural description ("the inequality bounds ... by ...") to a literal read when the
   text layer is garbled or the display equation is long; never import a claim from the context; name a symbol's relation exactly (E_i) or leave it out.
   This is what DeepSeek does when it is "minor" instead of "wrong".
2. Keep the 26B-A4B as the quality tier. More LaTeX in training would not close the gap; the model's reading of dense expressions is the limit.
3. For the E4B, the same guidance on a re-generation of the display-equation rows only (1,316 of 34,150 passages have LaTeX display equations) is the
   cheap test, not a full run.
4. Judge notes: single judge per batch, so one disagreement moves a count; treat differences under ~2x as noise at n = 298.
