from rnmath import prompt


def test_display_equation_with_image_and_no_formula_layout():
    text = prompt.build_user_text(display_equation=True, text_layer="x t = mu", context_before="",
                                  context_after="", has_images=True)
    assert text.startswith("PASSAGE KIND: display equation\n" + prompt._IMAGE_LINE_WITH + "\n\nTEXT BEFORE")
    assert "<<<\n(none)\n>>>" in text
    assert text.endswith("Write what the narrator says in place of the passage.")


def test_formula_block_is_inserted_with_its_blank_lines():
    text = prompt.build_user_text(display_equation=True, text_layer="garbled", context_before="a",
                                  context_after="b", has_images=True, formulas=["x_t = \\mu"],
                                  formula_notes=["n1", "n1"])
    assert "THE EQUATION AS A FORMULA-RECOGNITION MODEL TRANSCRIBED IT" in text
    assert "<<<\nx_t = \\mu\n>>>" in text
    assert text.count("Note: n1") == 1
    assert "Where it and the image disagree, the image is right." in text


def test_no_image_no_formula_uses_text_only_line():
    text = prompt.build_user_text(display_equation=False, text_layer="let x be", context_before="",
                                  context_after="", has_images=False)
    assert prompt._IMAGE_LINE_NONE in text
    assert "sentence containing mathematics" in text
