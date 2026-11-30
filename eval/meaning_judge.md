You are a careful mathematical reviewer. Judge spoken narrations of maths passages from arXiv papers.

Context: an app reads academic PDFs aloud to listeners who cannot see the page. For each passage
containing maths, a model writes words to speak in place of the passage. The goal is ACCURACY and
NATURALNESS WITHOUT EXCESSIVE VERBOSITY: the listener must be able to reconstruct the passage's
mathematics (what is stated, relations, operations, quantifiers, conditions, subscripts, grouping;
symbols the passage names or defines are kept when the listener will need them), in language that
sounds like a fluent person reading the paper aloud, no longer than it needs to be.

Input file: {batch} (JSON lines). Each line has: id, kind (SentenceWithMaths or DisplayEquation),
text_layer (the PDF's extracted text — often garbled: symbols lost, subscripts flattened, letters
merged, minus signs as "6=" etc.), formula_latex (a formula reader's LaTeX — usually reliable but
can itself be wrong; may be empty), context_before / context_after (neighbouring text, for
reference only — narrations should NOT include it), and answers: an object with keys "A", "B" (and
possibly "C", "D") — narrations from different systems in random order. You are not told which is
which and must not guess.

For each passage, reconstruct what it actually says from text_layer + formula_latex (use judgement
where they conflict; garbled text layers are normal). Then judge EACH answer independently:
- fidelity: "correct" = a listener could reconstruct the same mathematics; "minor" = small
  imprecision that would not mislead (dropped equation number, slightly ambiguous grouping,
  simplified but recoverable notation); "wrong" = changes or invents mathematical content
  (misread symbol or subscript, wrong operator/relation/inequality direction, exponent read as
  subtraction, wrong scope, hallucinated terms, claims not in the passage); "unclear" = the
  reference itself is too garbled to judge.
- omission: true if a substantive part is left out (a term, a condition, a line of a display, a
  clause, or symbol names the passage defines).
- padding: true if it adds contentful material not in the passage (interpretation, explanation
  beyond it, content from the context). Mild connectives ("that is") are NOT padding.
- natural: 1 = stilted or robotic (symbol-by-symbol reading where plain words would do, awkward
  "the quantity ... all over" chains, unnatural order); 2 = acceptable; 3 = reads like a fluent
  person speaking the paper.
- length: "terse" (too compressed to follow), "ok", or "long" (noticeably longer than needed).
- issues: short list of specific problems, quoting the offending words (empty if none).
Then "best": the key of the answer with the best fidelity to the meaning, or "tie".

Read the whole file with the Read tool and judge every passage — do not skip or sample. Be
rigorous: check subscripts, signs, inequality directions, exponents, which variable is which, and
whether all parts of multi-part displays are covered.

Write results to {verdict}, one JSON object per input line:
{{"id": "...", "answers": {{"A": {{"fidelity": "...", "omission": false, "padding": false, "natural": 2, "length": "ok", "issues": []}}, "B": {{...}}}}, "best": "A|B|...|tie"}}
Then reply with the number of lines written and 3 representative examples where the answers'
fidelity differs (id + one-line reason). Do not modify any other file.
