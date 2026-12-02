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
EXTRA = {  # per size: stock-wrong, form gate stock/tuned, adapter dir, GGUF files, repo slug, human name, speed note
    "e2b": dict(slug="e2b", human="Gemma-4-E2B-it", stock="41%", gate="91.3% / 100%", adapter="adapter-e2b",
                q8="gemma-4-E2B-rnmath-Q8_0.gguf", q4="gemma-4-E2B-rnmath-Q4_K_M-imat.gguf", q4wrong="13%",
                speed="", mm="mmproj-gemma-4-E2B-it-BF16.gguf"),
    "e4b": dict(slug="e4b", human="Gemma-4-E4B-it", stock="22-27%", gate="97.7% / 99.9%", adapter="adapter-round5",
                q8="gemma-4-E4B-it-rnmath-r5-Q8_0.gguf", q4="gemma-4-E4B-it-rnmath-r5-Q4_K_M-imat.gguf", q4wrong="10%",
                speed="On CPU alone (Q4_K_M, one request) about 18.5 tokens/s, 23.3 with the MTP drafter.",
                mm="mmproj-gemma-4-E4B-it-BF16.gguf"),
    "26b-a4b": dict(slug="26b-a4b", human="Gemma-4-26B-A4B-it", stock="8%", gate="97.2% / 100%", adapter="adapter-26b",
                    q8="gemma-4-26B-A4B-rnmath-Q8_0.gguf", q4="gemma-4-26B-A4B-rnmath-Q4_K_M-imat.gguf", q4wrong="3%",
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

- Meaning was judged blind by language-model judges, one judge per passage, on 300 passages from 30 held-out arXiv papers. Numbers move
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
| wrong reading (300 held-out passages) | {e['stock']} | {p['wrong_tuned']} (Q4_K_M: {e['q4wrong']}) |
| app validator accepts (form gate) | {e['gate'].split(' / ')[0]} | {e['gate'].split(' / ')[1]} |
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

{request_section()}
{LIMITS}
{LIC.format(repo=p['base_repo'])}See `RECIPE.md` and {CODE} for how it was made.
"""


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: move it away first")
    recipe = (ROOT / "docs/recipe.md").read_text(encoding="utf-8")
    for name, e in EXTRA.items():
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
