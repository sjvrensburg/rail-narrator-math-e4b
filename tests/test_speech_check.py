from rnmath import speech_check as sc


def check(text, display=False, layer="the conditional variance of the series"):
    return sc.problems(text, display_equation=display, text_layer=layer)


def test_clean_narration_passes():
    assert check("The conditional variance at time t depends on the previous shock and variance.") == []


def test_symbols_are_rejected():
    assert any(p.startswith("symbols") for p in check("sigma_t squared equals omega"))
    assert any("math symbols" in p for p in check("the variance σ is positive"))
    assert any("math symbols" in p for p in check("the sum ∑ over i"))


def test_markdown_quotes_meta_preamble_and_citations():
    assert "markdown" in check("- the first term")
    assert "quotation marks" in check('the term is "shock"')
    assert "mentions image, text layer or transcription" in check("As the image shows, the variance grows.")
    assert "preamble" in check("Here is the narration: the variance grows.")
    assert "citation or equation marker" in check("as shown earlier (Smith, 2019) the variance grows")
    assert "citation or equation marker" in check("the model [12] is standard")


def test_length_limits():
    long_display = " ".join(["word"] * 80)
    assert any(p.startswith("too long") for p in check(long_display, display=True))
    assert check("The variance grows.", layer="a b c d e f") == []  # short prose under the limit passes


def test_empty_is_rejected():
    assert check("   ") == ["empty"]
