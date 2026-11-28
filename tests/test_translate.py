"""Tests for the translator: phrasebook, word-level rules, glossary,
duration-aware variants and confidence flags."""
from speechtranslate.translate import Translator, estimate_duration_ms, translate_text

GLOSSARY = {
    "meridian": "Meridian",
    "launch plan": "el plan de lanzamiento",
    "sprint review": "la revisión del sprint",
}

DEMO_EN_ES = [
    ("Good morning everyone.", "Buenos días a todos."),
    ("Today we will review the Meridian launch plan.",
     "Hoy revisaremos el plan de lanzamiento de Meridian."),
    ("The price is 40 dollars per month.", "El precio es 40 dólares al mes."),
    ("Please send the report before Friday.",
     "Por favor envíen el informe antes del viernes."),
    ("Thank you for your time.", "Gracias por su tiempo."),
    ("We will meet again next week.", "Nos reuniremos de nuevo la próxima semana."),
]


def test_demo_sentences_translate_exactly():
    t = Translator("en", "es", GLOSSARY)
    for source, expected in DEMO_EN_ES:
        result = t.translate(source)
        assert result.target == expected, source
        assert result.confidence == "high"
        assert result.via == "phrasebook"


def test_spanish_greeting_translates_back():
    t = Translator("es", "en")
    result = t.translate("Buenos días, ¿cómo están?")
    assert result.target == "Good morning, how are you?"
    assert result.confidence == "high"


def test_word_level_present_tense():
    t = Translator("en", "es")
    assert t.translate("We review the plan.").target == "Revisamos el plan."
    assert t.translate("We meet today.").target == "Nos reunimos hoy."


def test_word_level_future_and_imperative():
    t = Translator("en", "es")
    assert t.translate("We will review the plan.").target == "Revisaremos el plan."
    assert t.translate("Please review the plan.").target == "Por favor revisen el plan."
    assert t.translate("Please send the report.").target == "Por favor envíen el informe."


def test_word_level_state_and_adjectives():
    t = Translator("en", "es")
    assert t.translate("The report is ready.").target == "El informe está listo."
    assert t.translate("The price is low.").target == "El precio es bajo."
    assert t.translate("The new plan is ready.").target == "El plan nuevo está listo."
    assert t.translate("The reports are ready.").target == "Los informes están listos."


def test_word_level_noun_after_determiner():
    t = Translator("en", "es")
    assert t.translate("We will review the launch.").target == "Revisaremos el lanzamiento."


def test_glossary_forces_terms():
    t = Translator("en", "es", GLOSSARY)
    result = t.translate("Please share the sprint review.")
    assert result.target == "Por favor compartan la revisión del sprint."
    assert t.translate("Meridian is ready.").target == "Meridian está listo."


def test_duration_aware_picks_compact_for_short_source():
    t = Translator("en", "es")
    assert t.translate("Thank you.").target == "Gracias."
    assert t.translate("Thank you for your time.").target == "Gracias por su tiempo."
    # Compact is much closer in duration to the two-word source.
    assert estimate_duration_ms("Gracias.", "es") < estimate_duration_ms(
        "Gracias por su tiempo.", "es")


def test_numbers_flagged_and_listed():
    t = Translator("en", "es")
    result = t.translate("The price is 40 dollars per month.")
    assert "40" in result.numbers
    assert result.confidence == "high"  # phrasebook still trusts the words


def test_unknown_word_is_flagged_low_confidence():
    t = Translator("en", "es")
    result = t.translate("The report mentions Kubernetes.")
    assert result.confidence == "low"
    assert "kubernetes" in result.flagged


def test_context_keeps_last_two_sentences():
    t = Translator("en", "es")
    t.translate("Good morning everyone.")
    t.translate("The report is ready.")
    t.translate("We review the plan.")
    assert len(t.context) == 2
    assert t.context[-1] == "we review the plan"


def test_spanish_word_level_back():
    t = Translator("es", "en")
    assert t.translate("El informe está listo.").target == "The report is ready."
    assert t.translate("El precio es bajo.").target == "The price is low."


def test_empty_and_stateless_helper():
    assert translate_text("", "en", "es").target == ""
    assert translate_text("Thank you.", "en", "es").target == "Gracias."
