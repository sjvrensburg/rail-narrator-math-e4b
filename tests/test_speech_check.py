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


def test_length_limit_counts_spoken_notation():
    from rnmath.speech_check import spoken_length
    assert spoken_length("the variance grows") == 3
    # "XTt=1" is spoken "the sum over t from one to T": five atoms, not one word
    assert spoken_length("XTt=1") == 5
    layer = "Furthermore s2(θ, ε) = (2T)−1 XTt=1 (ζ2t − 1) 11 +ft ∂ft∂θ3 + 1ht ∂ht ∂θ3 ."
    reading = ("Furthermore, s sub 2 of theta and epsilon equals one over two T, times the sum from t "
               "equals one to T of zeta sub t squared minus one, times the quantity one over one plus f "
               "sub t times the partial derivative of f sub t with respect to theta sub 3, plus one over "
               "h sub t times the partial derivative of h sub t with respect to theta sub 3.")
    assert check(reading, layer=layer) == []  # a faithful reading of a dense formula passes
    essay = " ".join([reading] * 3)
    assert any(p.startswith("too long") for p in check(essay, layer=layer))


def test_meta_words_the_document_uses_are_content():
    layer = "the captured image under specific illumination is I(x, y)"
    assert check("The captured image under this illumination is I of x and y.", layer=layer) == []
    assert any(p.startswith("mentions") for p in check("As the image shows, the variance grows."))
