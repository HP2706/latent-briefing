from experiments.latent_briefing.modal_runner import _choice_from_text


def test_choice_from_text_uses_first_standalone_marker() -> None:
    assert _choice_from_text("B\nThis is the correct answer based on context.") == "B"
    assert _choice_from_text("answer: D.") == "D"
    assert _choice_from_text("because option c fits") == "C"
