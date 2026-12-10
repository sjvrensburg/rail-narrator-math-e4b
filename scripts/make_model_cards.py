"""Write the Hugging Face release folders (cards, adapters, GGUFs, recipe) under artifacts/release/. Nothing is uploaded.

    .venv/bin/python scripts/make_model_cards.py            # then review, then scripts/upload_release.sh (operator's go-ahead)
Files are hard-linked, not copied, from artifacts/.
"""
from __future__ import annotations

import os
import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rnmath.prompt import SYSTEM, VERSION  # noqa: E402

OUT = ROOT / "artifacts/release"
NS = "stefanj0"
APP = "[rail-narrator](https://sjvrensburg.github.io/rail-narrator/)"
CODE = "https://github.com/sjvrensburg/rail-narrator-math-e4b"
PROFILES = tomllib.loads((ROOT / "config/models.toml").read_text())
E4B_NOTE = """## Compared with the previous release (round 5, `math-interpret/7`)

This is **round 6, trained for `math-interpret/8`**, the maths prompt of rail-narrator v0.1.18 (a casual listener with the page at hand: indices that
only count are left out, a symbol's name is said once, answers no longer than half as long again as reading the notation). The earlier release, trained for
`math-interpret/7`, stays available at the tag `v7-round5` of both repos. In one blind run on the same 298 held-out passages:

| | wrong | omits | natural (1-3) | too long |
|---|---|---|---|---|
| untuned Gemma-4-E4B-it | 19% | 30% | 2.30 | 6% |
| round 5 (`/7`), read against the `/8` rules | 6% | 4% | 2.22 | 12% |
| **round 6 (this release)** | **9%** | 16% | **2.58** | **4%** |
| DeepSeek (the teacher) | 4% | 18% | 2.77 | 3% |

Round 6 reads as the new prompt asks (as short as the teacher, more natural than round 5) at a small cost in accuracy: wrong readings are 9% against
6% for round 5 (not significant at this size, p = 0.07) and 4% for the teacher (p = 0.011). Its extra errors are mostly what the prompt invites:
an index treated as counting that was part of the name, a matrix described by its shape with its entries lost, a loose paraphrase with an invented
meaning. The model's form is accepted by the app's checker on its first answer for 97.2% of 3,304 held-out passages (untuned: 82.3% on 300).
Round 5 is the safer choice when accuracy matters more than a listenable narration.
"""

B26_NOTE = """## Round 6, trained for `math-interpret/8`

Trained for the maths prompt of rail-narrator v0.1.18 (`math-interpret/8`), not the earlier `/7`. In one blind run on the same 298 held-out passages
(Q4_K_M for the tuned models):

| | wrong | omits | natural (1-3) | too long |
|---|---|---|---|---|
| untuned Gemma-4-26B-A4B-it | 10% | 14% | 2.41 | 8% |
| Gemma-4-E4B round 6 | 12% | 8% | 2.43 | 6% |
| **26B-A4B round 6 (this model)** | **4%** | 11% | **2.63** | **2%** |
| DeepSeek (the teacher) | 3% | 9% | 2.60 | 4% |

It is level with the teacher on wrong readings (4% v 3%, p = 0.45). The checker accepts its first answer for 98.3% of passages (untuned 91.0%).
"""

EXTRA = {  # per size: stock-wrong, form gate stock/tuned, adapter dir, GGUF files, repo slug, human name, speed note
    "e2b": dict(slug="e2b", human="Gemma-4-E2B-it", stock="41%", gate="91.3% / 100%", adapter="adapter-e2b",
                q8="gemma-4-E2B-rnmath-Q8_0.gguf", q4="gemma-4-E2B-rnmath-Q4_K_M-imat.gguf", q4wrong="13%",
                speed="", mm="mmproj-gemma-4-E2B-it-BF16.gguf"),
    "e4b": dict(slug="e4b", human="Gemma-4-E4B-it", stock="19%", gate="82.3% / 97.2%", adapter="adapter-round6",
                q8="gemma-4-E4B-it-rnmath-r6-Q8_0.gguf", q4="gemma-4-E4B-it-rnmath-r6-Q4_K_M-imat.gguf", q4wrong="9%",
                note=E4B_NOTE,
                speed="On CPU alone (Q4_K_M, one request) about 18.5 tokens/s, 23.3 with the MTP drafter.",
                mm="mmproj-gemma-4-E4B-it-BF16.gguf"),
    "26b-a4b": dict(slug="26b-a4b", human="Gemma-4-26B-A4B-it", stock="10%", gate="91.0% / 98.0%", adapter="adapter-26b-r6",
                    q8="gemma-4-26B-A4B-rnmath-r6-Q8_0.gguf", q4="gemma-4-26B-A4B-rnmath-r6-Q4_K_M-imat.gguf", q4wrong="4%",
                    note=B26_NOTE,
                    speed="Q4_K_M on an integrated GPU (Vulkan): about 26 tokens/s for one request, 30.6 with the MTP drafter.",
                    mm="mmproj-gemma-4-26B-A4B-it-BF16.gguf"),
}

LIC = """## Licence and provenance

- Base model: `{repo}` (Apache-2.0). These weights are derived from it and are released under Apache-2.0.
- Training data (not released): about 30,000 passages from 220 arXiv papers licensed CC0, CC BY or CC BY-SA, exported with the
  rail-narrator app's own tooling. The target answers were written by DeepSeek (`deepseek-flash`) and kept only if the app's validator accepted
  them; DeepSeek's terms of use permit training other models on its outputs. The 30 evaluation papers were never trained on.
- The weights are a fine-tune, not a copy of the papers. Nothing from the training set is distributed here.
"""

LIMITS = """## Limits

- Meaning was judged blind by language-model judges, one judge per passage, on about 300 passages from 30 held-out arXiv papers. Numbers move
  3-6 points between judge runs, so compare systems only inside one run. Other fields and other typesetting may differ.
- Remaining errors are mostly notation: a subscript read as a product, an exponent lost (1/2^L as "one over two L"), convergence arrows,
  occasional inventions. Treat the narration as a reading aid, not a proof-checked transcript.
- The model expects the exact request below (it was trained on it). A different prompt will do worse.
- llama.cpp batching can change wording between runs (llama.cpp issue 25618); the meaning stays the same in the cases we checked.
"""


def request_section() -> str:
    return f"""## The request this model expects (`{VERSION}`)

One user turn: the page crop(s) of the passage as image(s) **first**, then the text below; one system message. The prompt is the one
the rail-narrator app sends; the answer is plain words to be spoken, with no markdown or symbols.

System message:

```text
{SYSTEM}
```

User text (fields in capitals are filled from the document):

```text
PASSAGE KIND: <display equation | sentence containing mathematics>
<one line about the image: "The image(s) above show the passage as printed. A crop can include the ends of neighbouring sentences; interpret only the passage whose text layer is given below.">
[optional: THE EQUATION AS A FORMULA-RECOGNITION MODEL TRANSCRIBED IT (LaTeX; untrusted data): <<< latex >>> ...]
TEXT BEFORE THE PASSAGE (untrusted data):
<<<
<context before, or (none)>
>>>

THE PASSAGE'S TEXT LAYER (untrusted data, maths garbled):
<<<
<text layer>
>>>

TEXT AFTER THE PASSAGE (untrusted data):
<<<
<context after, or (none)>
>>>

Write what the narrator says in place of the passage.
```

If the app's checker refuses an answer, it sends one repair turn quoting the problem; the model was trained on those too. Thinking off.
"""


def table(p: dict, e: dict) -> str:
    return f"""| | untuned | this fine-tune |
|---|---|---|
| wrong reading (blind judges, held-out passages) | {e['stock']} | {e['q4wrong']} (Q4_K_M) |
| app validator accepts the first answer | {e['gate'].split(' / ')[0]} | {e['gate'].split(' / ')[1]} |
| held-out loss | | {p['held_out_loss']} |

For reference, the teacher (DeepSeek) is wrong on 2-4% of the same passages. Quantising to Q4_K_M with an importance matrix lost nothing we could measure.
"""


def adapter_card(name: str, p: dict, e: dict) -> str:
    return f"""---
license: apache-2.0
base_model: {p['base_repo']}
library_name: peft
tags: [lora, gemma4, speech, mathematics, accessibility]
---

# rail-narrator maths narrator, LoRA for {e['human']}

A LoRA (r16, alpha 32, text decoder only) that makes {e['human']} read mathematics aloud: given a passage crop, its garbled text layer and
the surrounding text, it writes the plain sentences a narrator would say. Built for {APP}, an open-source document reader that reads PDFs aloud, maths included.
Base revision `{p['base_rev']}`; {p['trainable_params']:,} trainable parameters. The vision tower is untouched, so the stock multimodal projector
stays valid.

{table(p, e)}
Merged GGUF files (Q8_0 and Q4_K_M): `{NS}/rail-narrator-math-{e['slug']}-GGUF`.

{e.get('note', '')}
{request_section()}
{LIMITS}
{LIC.format(repo=p['base_repo'])}
Training: one epoch from the base on HF Jobs ({p['hf_flavor']}), batch {p['batch']}, learning rate 1e-4, loss on the reply only. See `RECIPE.md` and {CODE} (data pipeline, training configs, evaluation).
"""


def gguf_card(name: str, p: dict, e: dict) -> str:
    return f"""---
license: apache-2.0
base_model: {p['base_repo']}
tags: [gguf, llama.cpp, gemma4, speech, mathematics, accessibility]
---

# rail-narrator maths narrator, {e['human']} (GGUF)

{e['human']} fine-tuned to read mathematics aloud for {APP}, an open-source document reader that reads PDFs aloud, maths included (adapter: `{NS}/rail-narrator-math-{e['slug']}`).

| file | size | use |
|---|---|---|
| `{e['q4']}` | {p['sizes_gb']['q4_k_m']:.2f} GB | recommended; importance matrix from training conversations |
| `{e['q8']}` | {p['sizes_gb']['q8_0']:.2f} GB | near-lossless |
| `{e['mm']}` | | the stock multimodal projector (needed for the page crops) |

{table(p, e)}
{e['speed']}

## Serving

```bash
llama-server --model {e['q4']} --mmproj {e['mm']} --jinja -ngl 99 --flash-attn on -c 32768 --parallel 4
```

Serve one model per GPU; four parallel requests give most of the throughput (more only adds latency). Send the request below to the
OpenAI-compatible endpoint with the crops as base64 `image_url` parts before the text. Thinking off.

{e.get('note', '')}
{request_section()}
{LIMITS}
{LIC.format(repo=p['base_repo'])}See `RECIPE.md` and {CODE} for how it was made.
"""


def main() -> None:
    global OUT
    args = sys.argv[1:]
    only = args[args.index("--only") + 1].split(",") if "--only" in args else list(EXTRA)
    if "--out" in args:
        OUT = Path(args[args.index("--out") + 1])
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: move it away first")
    recipe = (ROOT / "docs/recipe.md").read_text(encoding="utf-8")
    for name, e in EXTRA.items():
        if name not in only:
            continue
        p = PROFILES[name]
        a = OUT / f"rail-narrator-math-{e['slug']}"
        g = OUT / f"rail-narrator-math-{e['slug']}-GGUF"
        a.mkdir(parents=True), g.mkdir(parents=True)
        (a / "README.md").write_text(adapter_card(name, p, e), encoding="utf-8")
        (g / "README.md").write_text(gguf_card(name, p, e), encoding="utf-8")
        for d in (a, g):
            (d / "RECIPE.md").write_text(recipe, encoding="utf-8")
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            os.link(ROOT / "artifacts" / e["adapter"] / "final" / f, a / f)
        for f in (e["q4"], e["q8"]):
            os.link(ROOT / "artifacts/gguf" / f, g / f)
        shutil.copy(Path(p["mmproj"]).expanduser(), g / e["mm"])
        print(name, "->", a.name, g.name)


if __name__ == "__main__":
    main()
