"""
Dutton AI Detector 3.0 — Experimental Robust Preprocessing
Improves upon V2 by:
  1. Unwrapping hard single-newline editorial wraps (common in RAID/arXiv/news extracts)
     while preserving true double-newline paragraph breaks.
  2. Stripping email header boilerplate ('Subject:', 'From:', 'To:', 'Date:') so business
     email headers do not masquerade as authorship signals.
  3. Tracking length, script, English stopword confidence, quote/code ratios, and invisible chars.
"""

import re
import unicodedata
from dataclasses import dataclass, field

MIN_WORDS = 10
LOW_EVIDENCE_WORDS = 60
HIGH_EVIDENCE_WORDS = 120
MAX_TEXT_CHARS = 100_000

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_QUOTED_SPAN_RE = re.compile(r'(?:"[^"\n]{25,}"|“[^”\n]{25,}”|^\s*>.*$)', re.MULTILINE)
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```|(?:^|\n)(?: {4}|\t)[^\n]+", re.MULTILINE)
_EMAIL_HEADER_RE = re.compile(r"^(?:Subject|From|To|Cc|Bcc|Date|Sent|Reply-To):[^\n]*\n?", re.IGNORECASE | re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“(\[])|\n{2,}")

_EN_FUNCTION_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "is", "are", "was", "were", "been", "has", "had", "can", "could",
    "should", "which", "when", "what", "who", "how", "more", "if", "so",
}


@dataclass
class TextQualityV3:
    valid: bool
    word_count: int
    char_count: int
    sentence_count: int
    english_confidence: float
    language_supported: bool
    detected_language: str
    quote_ratio: float
    code_ratio: float
    invisible_char_count: int
    evidence_level: str
    warnings: list[str] = field(default_factory=list)
    rejection_reason: str | None = None


@dataclass
class PreprocessedV3:
    raw_text: str
    normalized_text: str
    analysis_text: str
    quality: TextQualityV3


def unwrap_editorial_linebreaks(text: str) -> str:
    """
    Rejoins hard single-newline wraps inside paragraphs (e.g. arXiv abstracts,
    news scrapes) while keeping genuine double-newline paragraph breaks and list items.
    """
    paras = re.split(r"\n\s*\n", text)
    cleaned_paras = []
    for p in paras:
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        if not lines:
            continue
        # Preserve bulleted/numbered lists cleanly
        if len(lines) >= 2 and sum(1 for ln in lines if re.match(r"^(?:[-*•]|\d+[.)])\s", ln)) >= 2:
            cleaned_paras.append("\n".join(lines))
        else:
            cleaned_paras.append(" ".join(lines))
    return "\n\n".join(cleaned_paras).strip()


def split_sentences_v3(text: str) -> list[str]:
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if len(s.strip()) > 3]
    if not parts and text.strip():
        return [text.strip()]
    return parts


def preprocess_v3(raw_text: str) -> PreprocessedV3:
    if raw_text is None or not isinstance(raw_text, str):
        q = TextQualityV3(
            valid=False, word_count=0, char_count=0, sentence_count=0,
            english_confidence=0.0, language_supported=False, detected_language="none",
            quote_ratio=0.0, code_ratio=0.0, invisible_char_count=0,
            evidence_level="Insufficient", rejection_reason="Input must be non-empty text."
        )
        return PreprocessedV3("", "", "", q)

    if len(raw_text) > MAX_TEXT_CHARS:
        raw_text = raw_text[:MAX_TEXT_CHARS]

    invisible_count = len(_INVISIBLE_CHARS_RE.findall(raw_text))
    norm = unicodedata.normalize("NFKC", raw_text)
    norm = _INVISIBLE_CHARS_RE.sub("", norm)
    norm = norm.replace("\r\n", "\n").replace("\r", "\n")
    norm = re.sub(r"[ \t]+", " ", norm).strip()

    # Strip boilerplate email header lines if at least 15 words of body remain
    body_no_hdr = _EMAIL_HEADER_RE.sub("", norm).strip()
    if len(body_no_hdr.split()) >= 15:
        norm = body_no_hdr

    norm = unwrap_editorial_linebreaks(norm)
    char_count = len(norm)
    words = re.findall(r"\S+", norm)
    word_count = len(words)

    if word_count == 0:
        q = TextQualityV3(
            valid=False, word_count=0, char_count=0, sentence_count=0,
            english_confidence=0.0, language_supported=False, detected_language="empty",
            quote_ratio=0.0, code_ratio=0.0, invisible_char_count=invisible_count,
            evidence_level="Insufficient", rejection_reason="No text provided."
        )
        return PreprocessedV3(raw_text, norm, "", q)

    quoted_chars = sum(len(m.group(0)) for m in _QUOTED_SPAN_RE.finditer(norm))
    code_chars = sum(len(m.group(0)) for m in _CODE_BLOCK_RE.finditer(norm))
    quote_ratio = min(1.0, quoted_chars / max(1, char_count))
    code_ratio = min(1.0, code_chars / max(1, char_count))

    prose = _CODE_BLOCK_RE.sub(" ", norm)
    prose = _QUOTED_SPAN_RE.sub(" ", prose)
    prose = re.sub(r"\s+", " ", prose).strip()
    analysis_text = prose if len(prose.split()) >= MIN_WORDS else norm

    # Language & script classification (explicitly separates Indic scripts from English)
    alpha_chars = [c for c in norm if c.isalpha()]
    latin_alpha = [c for c in alpha_chars if ("a" <= c.lower() <= "z")]
    devanagari = [c for c in alpha_chars if ("\u0900" <= c <= "\u097f")]
    gurmukhi = [c for c in alpha_chars if ("\u0a00" <= c <= "\u0a7f")]

    n_alpha = max(1, len(alpha_chars))
    latin_ratio = len(latin_alpha) / n_alpha
    deva_ratio = len(devanagari) / n_alpha
    gurm_ratio = len(gurmukhi) / n_alpha

    lc_tokens = re.findall(r"\b[a-z']+\b", norm.lower())
    stop_hits = sum(1 for t in lc_tokens if t in _EN_FUNCTION_WORDS)
    stop_rate = stop_hits / max(1, len(lc_tokens))
    english_conf = 0.2 if len(alpha_chars) < 10 else min(1.0, 0.55 * latin_ratio + 0.45 * min(1.0, stop_rate / 0.22))

    language_supported = english_conf >= 0.48 and latin_ratio >= 0.72
    if deva_ratio >= 0.40:
        detected_lang = "Hindi (Devanagari — unsupported by English calibration)"
    elif gurm_ratio >= 0.40:
        detected_lang = "Punjabi (Gurmukhi — unsupported by English calibration)"
    elif latin_ratio < 0.50:
        detected_lang = "Non-Latin script (unsupported)"
    elif not language_supported:
        detected_lang = "Non-English or mixed-script text (unsupported)"
    else:
        detected_lang = "English"

    sentences = split_sentences_v3(analysis_text)
    warnings: list[str] = []
    valid = True
    rejection_reason = None

    if word_count < MIN_WORDS:
        valid = False
        rejection_reason = f"Text too short ({word_count} words; minimum {MIN_WORDS} required)."
        evidence_level = "Insufficient"
    else:
        if word_count < LOW_EVIDENCE_WORDS:
            evidence_level = "Low"
            warnings.append(f"Short submission ({word_count} words): elevated variance under {LOW_EVIDENCE_WORDS} words.")
        elif word_count < HIGH_EVIDENCE_WORDS:
            evidence_level = "Moderate"
        else:
            evidence_level = "High"

        if not language_supported:
            evidence_level = "Low"
            warnings.append(f"Language gate triggered ({detected_lang}); English statistical estimates are suppressed.")
        if quote_ratio > 0.35:
            warnings.append(f"High quote proportion (~{quote_ratio:.0%}); quoted material isolated.")
        if code_ratio > 0.35:
            warnings.append(f"High code proportion (~{code_ratio:.0%}).")
        if invisible_count > 3:
            warnings.append(f"Stripped {invisible_count} zero-width/invisible Unicode character(s).")

    q = TextQualityV3(
        valid=valid,
        word_count=word_count,
        char_count=char_count,
        sentence_count=len(sentences),
        english_confidence=round(english_conf, 4),
        language_supported=language_supported,
        detected_language=detected_lang,
        quote_ratio=round(quote_ratio, 4),
        code_ratio=round(code_ratio, 4),
        invisible_char_count=invisible_count,
        evidence_level=evidence_level,
        warnings=warnings,
        rejection_reason=rejection_reason,
    )
    return PreprocessedV3(raw_text=raw_text, normalized_text=norm, analysis_text=analysis_text, quality=q)
