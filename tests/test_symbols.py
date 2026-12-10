"""rnmath.symbols: a repair that passes the notation rule by dropping the passage's symbols is refused."""

from rnmath.symbols import spoken_symbols, symbol_loss_problem

PASSAGE = "dα, dβ and dγ are the lengths of the bisectors of the external angles"


def test_spoken_forms_normalise():
    assert spoken_symbols("O sub alpha and O alpha") == {"o alpha"}
    assert spoken_symbols("the triangle's sides b and c, and x 2") == {"b", "c", "x 2"}
    assert spoken_symbols("A triangle; I think") == set()  # ordinary words, not symbols
    assert spoken_symbols("beta gamma over alpha") == {"alpha", "beta", "gamma"}  # a product


def test_dropping_defined_symbols_is_refused():
    first = "d sub alpha, d sub beta, and d sub gamma are the lengths of the bisectors."
    assert symbol_loss_problem(first, "The three lengths are those of the bisectors.", PASSAGE)
    assert symbol_loss_problem(first, "The bisectors have lengths d alpha, d beta and d gamma.", PASSAGE) is None


def test_symbols_not_in_the_passage_may_go():
    first = "q sub alpha and q sub beta are the lengths."  # the passage has no q
    assert symbol_loss_problem(first, "These are the lengths.", PASSAGE) is None


def test_one_symbol_is_not_enough_to_judge():
    assert symbol_loss_problem("d sub alpha is a length.", "It is a length.", PASSAGE) is None


def test_counting_index_may_go_but_not_the_symbol():
    """math-interpret/8: "x sub t" said "x" keeps the symbol; saying neither loses it."""
    passage = "x_t and y_t are the series, and x_t = a y_t"
    first = "x sub t and y sub t are the series."
    assert symbol_loss_problem(first, "The series x and y are related.", passage) is None
    assert symbol_loss_problem(first, "The two series are related.", passage)
