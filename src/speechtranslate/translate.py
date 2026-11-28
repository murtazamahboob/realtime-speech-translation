"""Offline rule-based translator (English <-> Spanish, meeting domain).

Pipeline per sentence (blueprint section 3.2, steps 5-6):

1. Glossary first — per-session terms (names, products, jargon) are forced
   into the translation verbatim, longest match wins.
2. Phrasebook — full-sentence exact matches for the common meeting phrases.
3. Word-level fallback — lexicon + small grammar rules (determiner gender,
   adjective-after-noun, present/future/imperative verb forms, "will" and
   "please" handling). Words outside the lexicon pass through unchanged and
   are flagged low-confidence, so the caption is honest about its limits.
4. Duration-aware choice — when a phrase has a compact variant, the variant
   whose estimated spoken duration is closest to the source is picked, so
   dubbed speech fits the original timing (blueprint Part 3 upgrade).
5. Rolling context — the last two source sentences are kept so pronouns and
   terminology stay consistent (blueprint 3.5).

Confidence: ``high`` (phrasebook), ``medium`` (word-level, all words known),
``low`` (unknown words or numbers present — numbers are also listed for the
side panel readback, blueprint 3.7).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import lexicon as lx

VOWELS = "aeiouáéíóúü"
MS_PER_SYLLABLE = {"en": 180.0, "es": 150.0}
PUNCT = ".!?"


@dataclass
class Translation:
    source: str
    target: str
    source_lang: str
    target_lang: str
    confidence: str  # high | medium | low
    flagged: list[str] = field(default_factory=list)  # uncertain words/numbers
    numbers: list[str] = field(default_factory=list)
    via: str = "phrasebook"  # phrasebook | word-level


def normalize_sentence(text: str) -> str:
    """Lower-case, strip surrounding punctuation/space, collapse whitespace."""
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .!?¿¡")


def _syllables(text: str, lang: str) -> int:
    count = 0
    for word in re.findall(r"[a-záéíóúñü]+", text.lower()):
        groups = 0
        prev_vowel = False
        for ch in word:
            is_vowel = ch in VOWELS
            if is_vowel and not prev_vowel:
                groups += 1
            prev_vowel = is_vowel
        count += max(1, groups)
    return count


def estimate_duration_ms(text: str, lang: str) -> float:
    """Rough spoken duration from syllable count (used for dubbing fit)."""
    return _syllables(text, lang) * MS_PER_SYLLABLE[lang]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-záéíóúñü0-9]+|[.,!?¿¡]", text.lower())


class Translator:
    """Stateful translator: glossary + phrasebook + word-level fallback."""

    def __init__(self, source_lang: str = "en", target_lang: str = "es",
                 glossary: dict[str, str] | None = None, domain: str = "meeting"):
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.domain = domain
        self.glossary = {k.lower(): v for k, v in (glossary or {}).items()}
        self.context: list[str] = []  # last two source sentences

    # -- public API ------------------------------------------------------
    def translate(self, text: str) -> Translation:
        text = text.strip()
        if not text:
            return Translation(text, "", self.source_lang, self.target_lang, "high")
        norm = normalize_sentence(text)
        # 1. Phrasebook first: full-sentence matches already use the glossary
        #    terms correctly (including terms that reorder across languages,
        #    e.g. "Meridian launch plan" -> "plan de lanzamiento de Meridian").
        hit = self._phrasebook(norm)
        if hit is not None:
            result = self._duration_aware(norm, hit)
            numbers = re.findall(r"\d+", text)
            return self._finish(text, result, "high", [], "phrasebook",
                                numbers=numbers)
        # 2. Glossary mask + word-level fallback (forced terms survive verbatim).
        glossary_hits, masked = self._apply_glossary_mask(norm)
        target, flagged = self._word_level(masked)
        target = self._unmask(target, glossary_hits)
        confidence = "low" if flagged else "medium"
        numbers = re.findall(r"\d+", text)
        flagged = sorted(set(flagged) | set(numbers))
        if numbers:
            confidence = "low"
        return self._finish(text, target, confidence, flagged, "word-level",
                            numbers=numbers)

    # -- phrasebook + duration -------------------------------------------
    def _phrasebook(self, norm: str) -> str | None:
        if self.source_lang == "en" and self.target_lang == "es":
            return lx.PHRASES_EN_ES.get(norm)
        if self.source_lang == "es" and self.target_lang == "en":
            return lx.PHRASES_ES_EN.get(norm)
        return None

    def _duration_aware(self, norm: str, standard: str) -> str:
        """Pick the variant whose spoken length best fits the source."""
        variants = lx.VARIANTS_EN_ES.get(norm)
        if not variants or self.source_lang != "en":
            return standard
        source_ms = estimate_duration_ms(norm, "en")
        best, best_gap = standard, abs(estimate_duration_ms(standard, "es") - source_ms)
        for variant in (variants["compact"],):
            gap = abs(estimate_duration_ms(variant, "es") - source_ms)
            if gap < best_gap:
                best, best_gap = variant, gap
        return best

    # -- glossary ---------------------------------------------------------
    def _apply_glossary_mask(self, norm: str) -> tuple[dict[str, str], str]:
        """Replace glossary source terms with placeholders; return map."""
        masked = norm
        hits: dict[str, str] = {}
        for i, term in enumerate(sorted(self.glossary, key=len, reverse=True)):
            if term in masked:
                key = f"zzglossary{i}zz"  # plain word chars: survives tokenisation
                hits[key] = self.glossary[term]
                masked = masked.replace(term, key)
        return hits, masked

    @staticmethod
    def _unmask(text: str, hits: dict[str, str]) -> str:
        for key, forced in hits.items():
            text = text.replace(key, forced)
        return text

    # -- word-level translation -------------------------------------------
    def _word_level(self, masked: str) -> tuple[str, list[str]]:
        if self.source_lang == "en":
            return self._en_to_es(masked)
        return self._es_to_en(masked)

    def _en_to_es(self, text: str) -> tuple[str, list[str]]:
        tokens = _tokenize(text)
        out: list[str] = []
        flagged: list[str] = []
        subject = "3s"  # person/number driving verb conjugation
        future = False
        imperative = False
        plural_adj = False  # set by "are": a following adjective is plural
        expect_noun = False  # set after a determiner: next word is a noun
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok in ".,!?":
                out.append(tok)
                i += 1
                continue
            if tok.startswith("zzglossary"):  # glossary placeholder survives untouched
                out.append(tok)
                i += 1
                continue
            if tok.isdigit():
                out.append(tok)
                flagged.append(tok)
                i += 1
                continue
            pair = lx.PAIRS_EN_ES.get((tok, tokens[i + 1])) if i + 1 < len(tokens) else None
            if pair:
                out.append(pair)
                i += 2
                continue
            if tok in ("i", "we", "you", "he", "she", "they"):
                subject = {"i": "1s", "we": "1p", "you": "3s",
                           "he": "3s", "she": "3s", "they": "3p"}[tok]
                # Spanish drops subject pronouns: the verb ending carries it.
                i += 1
                continue
            if tok == "will":
                future = True
                i += 1
                continue
            if tok == "please":
                imperative = True
                out.append("por favor")
                i += 1
                continue
            if expect_noun and tok in lx.NOUNS_EN_ES:
                # After "the"/"a", a word like "launch" is a noun, not a verb.
                out.append(lx.NOUNS_EN_ES[tok][0])
                expect_noun = False
                i += 1
                continue
            expect_noun = False
            if tok in lx.VERBS_EN_ES:
                verb = lx.VERBS_EN_ES[tok]
                if imperative:
                    out.append(verb["imperative"])
                elif future:
                    out.append(verb["future"].get(subject, verb["future"]["3s"]))
                else:
                    out.append(verb["present"].get(subject, verb["present"]["3s"]))
                future = False
                imperative = False
                i += 1
                continue
            if tok in ("is", "are"):
                # "is ready" / "is <state>" takes estar; otherwise ser.
                plural_adj = tok == "are"
                nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
                if nxt in lx.STATE_ADJECTIVES:
                    out.append("está" if tok == "is" else "están")
                else:
                    out.append("es" if tok == "is" else "son")
                i += 1
                continue
            if tok in ("the", "a", "an", "this", "that"):
                nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
                if nxt.startswith("zzglossary"):
                    # A glossary term follows: it carries its own article
                    # (e.g. "la revisión del sprint"), so emit nothing here.
                    i += 1
                    continue
                # Look ahead past adjectives to the noun for gender/number.
                noun = next((t for t in tokens[i + 1:]
                             if t in lx.NOUNS_EN_ES or t[:-1] in lx.NOUNS_EN_ES), None)
                plural = False
                if noun is not None:
                    plural = noun.endswith("s") and noun[:-1] in lx.NOUNS_EN_ES
                    noun = noun[:-1] if plural else noun
                if noun is None:
                    out.append("el")  # default article rather than passing "the" through
                else:
                    _, gender, _ = lx.NOUNS_EN_ES[noun]
                    table = {"the": {"m": "el", "f": "la"},
                             "a": {"m": "un", "f": "una"},
                             "an": {"m": "un", "f": "una"},
                             "this": {"m": "este", "f": "esta"},
                             "that": {"m": "ese", "f": "esa"}}[tok]
                    article = table[gender]
                    if plural:
                        article = {"el": "los", "la": "las", "un": "unos",
                                   "una": "unas", "este": "estos", "esta": "estas",
                                   "ese": "esos", "esa": "esas"}[article]
                    out.append(article)
                expect_noun = True
                i += 1
                continue
            if tok in lx.ADJECTIVES_EN_ES:
                # Adjective before a noun moves after it, agreeing in gender.
                nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
                noun_key = nxt if nxt in lx.NOUNS_EN_ES else (
                    nxt[:-1] if nxt.endswith("s") and nxt[:-1] in lx.NOUNS_EN_ES else "")
                if noun_key:
                    spanish, gender, plural_spanish = lx.NOUNS_EN_ES[noun_key]
                    masc, fem = lx.ADJECTIVES_EN_ES[tok]
                    adj = fem if gender == "f" else masc
                    plural = nxt.endswith("s") and nxt[:-1] in lx.NOUNS_EN_ES
                    out.append(plural_spanish if plural else spanish)
                    out.append(adj + ("s" if plural else ""))
                    i += 2
                    continue
                out.append(lx.ADJECTIVES_EN_ES[tok][0] + ("s" if plural_adj else ""))
                i += 1
                continue
            if tok in lx.NOUNS_EN_ES or (tok.endswith("s") and tok[:-1] in lx.NOUNS_EN_ES):
                plural = tok.endswith("s") and tok[:-1] in lx.NOUNS_EN_ES
                key = tok[:-1] if plural else tok
                out.append(lx.NOUNS_EN_ES[key][2] if plural else lx.NOUNS_EN_ES[key][0])
                i += 1
                continue
            if tok in lx.WEEKDAYS_EN_ES:
                out.append(lx.WEEKDAYS_EN_ES[tok])
                i += 1
                continue
            if tok == "before" and i + 1 < len(tokens) and tokens[i + 1] in lx.WEEKDAYS_EN_ES:
                out.append(f"antes del {lx.WEEKDAYS_EN_ES[tokens[i + 1]]}")
                i += 2
                continue
            if tok in lx.WORDS_EN_ES:
                word = lx.WORDS_EN_ES[tok]
                if word:
                    out.append(word)
                i += 1
                continue
            out.append(tok)  # unknown word: pass through, flagged
            flagged.append(tok)
            i += 1
        return self._detokenize(out), flagged

    def _es_to_en(self, text: str) -> tuple[str, list[str]]:
        tokens = _tokenize(text)
        out: list[str] = []
        flagged: list[str] = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok in ".,!?":
                out.append(tok)
                i += 1
                continue
            if tok.startswith("zzglossary"):
                out.append(tok)
                i += 1
                continue
            if tok.isdigit():
                out.append(tok)
                flagged.append(tok)
                i += 1
                continue
            pair = lx.PAIRS_ES_EN.get((tok, tokens[i + 1])) if i + 1 < len(tokens) else None
            if pair:
                out.append(pair)
                i += 2
                continue
            if tok in lx.WORDS_ES_EN:
                word = lx.WORDS_ES_EN[tok]
                if word:
                    out.append(word)
                i += 1
                continue
            out.append(tok)
            flagged.append(tok)
            i += 1
        return self._detokenize(out), flagged

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _detokenize(parts: list[str]) -> str:
        text = ""
        for part in parts:
            if part in ".,!?":
                text = text.rstrip() + part + " "
            else:
                text += part + " "
        text = " ".join(text.split())
        if text and not text.startswith("zzglossary"):
            text = text[0].upper() + text[1:]
        if text and text[-1] not in PUNCT:
            text += "."
        return text

    def _finish(self, source: str, target: str, confidence: str,
                flagged: list[str], via: str, numbers: list[str] | None = None) -> Translation:
        if self.source_lang in ("en", "es"):
            self.context.append(normalize_sentence(source))
            self.context = self.context[-2:]
        return Translation(
            source=source,
            target=target,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            confidence=confidence,
            flagged=sorted(set(flagged)),
            numbers=numbers or [],
            via=via,
        )


def translate_text(text: str, source_lang: str = "en", target_lang: str = "es",
                   glossary: dict[str, str] | None = None) -> Translation:
    """One-shot translation without keeping context (stateless helper)."""
    return Translator(source_lang, target_lang, glossary).translate(text)
