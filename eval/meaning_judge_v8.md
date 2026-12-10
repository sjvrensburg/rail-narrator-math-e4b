You are a careful mathematical reviewer. Judge spoken narrations of maths passages from arXiv papers.

Context: an app reads academic PDFs aloud to someone listening casually (math-interpret/8): following
the argument while they walk or work, glancing at the page now and then, where the passage being
read is highlighted. They want to understand what the paper is saying, NOT to be able to write the
equation down; the page holds the exact notation. For each passage containing maths, a model writes
words to speak in place of it. The rules the models were given: say what an expression MEANS; call a
quantity by its name in the document; say a symbol once beside its meaning when the passage introduces
it or the text goes on to use it; say a symbol as short as it can be while telling it apart from the
others (a subscript or mark that makes it a different quantity stays, "L sub c" beside "L sub r"); leave
out subscripts that only count along something (time, observation, iteration, lag) and sum/integral
limits; when unsure, describe the form rather than read it symbol by symbol; be brief (no longer to say
than reading the notation aloud, never more than half as long again); a sentence keeps its own prose;
no content the passage does not contain.
The goal is ACCURACY of meaning and NATURALNESS WITHOUT EXCESSIVE VERBOSITY. Do NOT penalise an answer
for leaving out an index that only counts, the limits of a sum, or the full term-by-term structure of a
long expression when it states correctly what the expression says; DO penalise a wrong or invented meaning,
a dropped symbol name the passage defines or the text uses again, a named quantity confused with another,
and an answer that reads notation symbol by symbol where a meaning was available.

Input file: {batch} (JSON lines). Each line has: id, kind (SentenceWithMaths or DisplayEquation),
text_layer (the PDF's extracted text — often garbled: symbols lost, subscripts flattened, letters
merged, minus signs as "6=" etc.), formula_latex (a formula reader's LaTeX — usually reliable but
can itself be wrong; may be empty), context_before / context_after (neighbouring text, for
reference only — narrations should NOT include it), and answers: an object with keys "A", "B" (and
possibly "C", "D") — narrations from different systems in random order. You are not told which is
which and must not guess.

For each passage, reconstruct what it actually says from text_layer + formula_latex (use judgement
where they conflict; garbled text layers are normal). Then judge EACH answer independently:
- fidelity: "correct" = a listener would understand what the passage states; "minor" = small
  imprecision that would not mislead (dropped equation number, slightly loose grouping,
  a simplification that keeps the meaning); "wrong" = changes or invents mathematical content
  (misread symbol or subscript, wrong operator/relation/inequality direction, exponent read as
  subtraction, wrong scope, hallucinated terms, claims not in the passage); "unclear" = the
  reference itself is too garbled to judge.
- omission: true if a substantive part of the MEANING is left out (a condition, a line of a display, a
  clause, a role, or the name of a symbol the passage defines or the text goes on to use). Leaving out
  a counting index or a sum limit is NOT an omission.
- padding: true if it adds contentful material not in the passage (interpretation, explanation
  beyond it, content from the context). Mild connectives ("that is") are NOT padding.
- natural: 1 = stilted or robotic (symbol-by-symbol reading where a meaning was available, awkward
  "the quantity ... all over" chains, unnatural order); 2 = acceptable; 3 = reads like a fluent
  person speaking the paper.
- length: "terse" (too compressed to follow), "ok", or "long" (noticeably longer than the brevity rule allows).
- issues: short list of specific problems, quoting the offending words (empty if none).
Then "best": the key of the answer with the best fidelity to the meaning, or "tie".

Read the whole file with the Read tool and judge every passage — do not skip or sample. Be
rigorous: check subscripts, signs, inequality directions, exponents, which variable is which, and
whether all parts of multi-part displays are covered.

Write results to {verdict}, one JSON object per input line:
{{"id": "...", "answers": {{"A": {{"fidelity": "...", "omission": false, "padding": false, "natural": 2, "length": "ok", "issues": []}}, "B": {{...}}}}, "best": "A|B|...|tie"}}
Then reply with the number of lines written and 3 representative examples where the answers'
fidelity differs (id + one-line reason). Do not modify any other file.
