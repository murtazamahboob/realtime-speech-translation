"""Bilingual lexicon for the offline rule-based translator.

English <-> Spanish, meeting domain. The translator is rule-based over this
bundled lexicon — it is not a neural MT model, and the README says so
plainly. The streaming, VAD, commit-rule, glossary, duration-aware and
latency machinery around it is real, and a real NLLB/Marian adapter can
replace :func:`speechtranslate.translate.translate_text` behind the same
interface.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Full-sentence phrasebook: normalised source -> standard translation.
# The demo meeting script is covered exactly here; word-level fallback
# handles compositional sentences outside the phrasebook.
# ---------------------------------------------------------------------------
PHRASES_EN_ES = {
    "good morning everyone": "Buenos días a todos.",
    "good morning": "Buenos días.",
    "today we will review the meridian launch plan": "Hoy revisaremos el plan de lanzamiento de Meridian.",
    "the price is 40 dollars per month": "El precio es 40 dólares al mes.",
    "please send the report before friday": "Por favor envíen el informe antes del viernes.",
    "thank you for your time": "Gracias por su tiempo.",
    "we will meet again next week": "Nos reuniremos de nuevo la próxima semana.",
    "thank you": "Gracias.",
    "how are you": "¿Cómo están?",
}

PHRASES_ES_EN = {
    # Keys are stored in normalised form (see translate.normalize_sentence):
    # no trailing punctuation, lower-case.
    "buenos días, ¿cómo están": "Good morning, how are you?",
    "buenos días": "Good morning.",
    "gracias por su tiempo": "Thank you for your time.",
    "gracias": "Thank you.",
    "nos reuniremos de nuevo la próxima semana": "We will meet again next week.",
    "hoy revisaremos el plan de lanzamiento de meridian": "Today we will review the Meridian launch plan.",
}

# Shorter variants used by duration-aware translation: when the standard
# translation would take much longer to speak than the source, the compact
# variant is chosen so dubbed speech still fits the original timing.
VARIANTS_EN_ES = {
    "thank you for your time": {"standard": "Gracias por su tiempo.", "compact": "Gracias."},
    "good morning everyone": {"standard": "Buenos días a todos.", "compact": "Buenos días."},
    "thank you": {"standard": "Gracias.", "compact": "Gracias."},
}

# ---------------------------------------------------------------------------
# Word-level lexicon. Nouns carry gender (m/f) and plural; verbs carry a
# small conjugation table; adjectives carry masculine/feminine forms.
# ---------------------------------------------------------------------------
# noun: (spanish, gender, plural_spanish)
NOUNS_EN_ES = {
    "report": ("informe", "m", "informes"),
    "plan": ("plan", "m", "planes"),
    "price": ("precio", "m", "precios"),
    "team": ("equipo", "m", "equipos"),
    "week": ("semana", "f", "semanas"),
    "month": ("mes", "m", "meses"),
    "day": ("día", "m", "días"),
    "morning": ("mañana", "f", "mañanas"),
    "meeting": ("reunión", "f", "reuniones"),
    "launch": ("lanzamiento", "m", "lanzamientos"),
    "time": ("tiempo", "m", "tiempos"),
    "friday": ("viernes", "m", "viernes"),
    "monday": ("lunes", "m", "lunes"),
    "tuesday": ("martes", "m", "martes"),
    "wednesday": ("miércoles", "m", "miércoles"),
    "thursday": ("jueves", "m", "jueves"),
    "saturday": ("sábado", "m", "sábados"),
    "sunday": ("domingo", "m", "domingos"),
    "everyone": ("todos", "m", "todos"),
    "dollar": ("dólar", "m", "dólares"),
    "agenda": ("agenda", "f", "agendas"),
    "update": ("actualización", "f", "actualizaciones"),
}

# adjective: (masculine, feminine)
ADJECTIVES_EN_ES = {
    "new": ("nuevo", "nueva"),
    "ready": ("listo", "lista"),
    "good": ("bueno", "buena"),
    "low": ("bajo", "baja"),
    "next": ("próximo", "próxima"),
    "last": ("pasado", "pasada"),
    "important": ("importante", "importante"),
}

# Adjectives that take "estar" (state) rather than "ser" with "is".
STATE_ADJECTIVES = {"ready"}

# verb: present {1s, 3s, 1p, 3p}, future {1p, 3s}, imperative formal plural.
# "meet" is reflexive (reunirse): the pronoun is part of the form.
VERBS_EN_ES = {
    "review": {
        "present": {"1s": "reviso", "3s": "revisa", "1p": "revisamos", "3p": "revisan"},
        "future": {"1p": "revisaremos", "3s": "revisará"},
        "imperative": "revisen",
    },
    "send": {
        "present": {"1s": "envío", "3s": "envía", "1p": "enviamos", "3p": "envían"},
        "future": {"1p": "enviaremos", "3s": "enviará"},
        "imperative": "envíen",
    },
    "meet": {
        "present": {"1s": "me reúno", "3s": "se reúne", "1p": "nos reunimos", "3p": "se reúnen"},
        "future": {"1p": "nos reuniremos", "3s": "se reunirá"},
        "imperative": "reúnanse",
    },
    "launch": {
        "present": {"1s": "lanzo", "3s": "lanza", "1p": "lanzamos", "3p": "lanzan"},
        "future": {"1p": "lanzaremos", "3s": "lanzará"},
        "imperative": "lancen",
    },
    "start": {
        "present": {"1s": "empiezo", "3s": "empieza", "1p": "empezamos", "3p": "empiezan"},
        "future": {"1p": "empezaremos", "3s": "empezará"},
        "imperative": "empiecen",
    },
    "finish": {
        "present": {"1s": "termino", "3s": "termina", "1p": "terminamos", "3p": "terminan"},
        "future": {"1p": "terminaremos", "3s": "terminará"},
        "imperative": "terminen",
    },
    "discuss": {
        "present": {"1s": "discuto", "3s": "discute", "1p": "discutimos", "3p": "discuten"},
        "future": {"1p": "discutiremos", "3s": "discutirá"},
        "imperative": "discutan",
    },
    "share": {
        "present": {"1s": "comparto", "3s": "comparte", "1p": "compartimos", "3p": "comparten"},
        "future": {"1p": "compartiremos", "3s": "compartirá"},
        "imperative": "compartan",
    },
    "prepare": {
        "present": {"1s": "preparo", "3s": "prepara", "1p": "preparamos", "3p": "preparan"},
        "future": {"1p": "prepararemos", "3s": "preparará"},
        "imperative": "preparen",
    },
}

WEEKDAYS_EN_ES = {
    "monday": "lunes",
    "tuesday": "martes",
    "wednesday": "miércoles",
    "thursday": "jueves",
    "friday": "viernes",
    "saturday": "sábado",
    "sunday": "domingo",
}

# Single words / fixed pairs outside the tables above.
WORDS_EN_ES = {
    "i": "yo",
    "we": "nosotros",
    "you": "usted",
    "he": "él",
    "she": "ella",
    "they": "ellos",
    "today": "hoy",
    "again": "de nuevo",
    "before": "antes de",
    "for": "por",
    "your": "su",
    "please": "por favor",
    "is": "es",
    "are": "son",
    "will": "",  # handled by the future-tense rule, not translated alone
    "a": "un",
    "an": "un",
    "in": "en",
    "on": "el",
    "of": "de",
    "per": "por",
    "and": "y",
    "with": "con",
    "not": "no",
}

# Two-word combinations handled before single words (word-level fallback).
PAIRS_EN_ES = {
    ("next", "week"): "la próxima semana",
    ("good", "morning"): "buenos días",
    ("thank", "you"): "gracias",
    ("how", "are"): "cómo están",
    ("per", "month"): "al mes",
    ("per", "week"): "a la semana",
}

# ---------------------------------------------------------------------------
# Spanish -> English (smaller mirror: phrasebook + the words the tests use).
# ---------------------------------------------------------------------------
WORDS_ES_EN = {
    "el": "the",
    "la": "the",
    "los": "the",
    "las": "the",
    "un": "a",
    "una": "a",
    "informe": "report",
    "informes": "reports",
    "precio": "price",
    "precios": "prices",
    "plan": "plan",
    "planes": "plans",
    "equipo": "team",
    "semana": "week",
    "mes": "month",
    "día": "day",
    "mañana": "morning",
    "reunión": "meeting",
    "tiempo": "time",
    "viernes": "Friday",
    "hoy": "today",
    "está": "is",
    "están": "are",
    "es": "is",
    "son": "are",
    "listo": "ready",
    "lista": "ready",
    "bajo": "low",
    "baja": "low",
    "nuevo": "new",
    "nueva": "new",
    "por": "for",
    "su": "your",
    "antes": "before",
    "del": "",
    "de": "of",
    "al": "per",
    "nos": "we",
    "reunimos": "meet",
    "reuniremos": "will meet",
    "revisamos": "review",
    "revisaremos": "will review",
    "gracias": "thank you",
    "buenos": "good",
    "días": "morning",
    "todos": "everyone",
    "cómo": "how",
    "están": "are",
}

PAIRS_ES_EN = {
    ("buenos", "días"): "good morning",
    ("nos", "reunimos"): "we meet",
    ("nos", "reuniremos"): "we will meet",
}
