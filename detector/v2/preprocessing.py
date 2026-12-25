"""
Dutton AI Detector 2.0 — Text Input Validation, Preprocessing & Quality Assessment
Handles Unicode normalization, invisible character detection, quote/code isolation,
language/script checks, and multi-window segmentation for long inputs.
"""

import re
import unicodedata
from dataclasses import dataclass

from detector.v2.schemas import TextQualityReport

MIN_WORDS = 10
LOW_EVIDENCE_WORDS = 50
HIGH_EVIDENCE_WORDS = 100
MAX_TEXT_CHARS = 100_000

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_QUOTED_SPAN_RE = re.compile(r'(?:"[^"\n]{20,}"|“[^”\n]{20,}”|^\s*>.*$)', re.MULTILINE)
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```|(?:^|\n)(?: {4}|\t)[^\n]+", re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“(\[])|\n{2,}")

# High-frequency English function words for robust language support verification
_EN_FUNCTION_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "is", "are", "was", "were", "been", "has", "had", "can", "could",
    "should", "which", "when", "what", "who", "how", "more", "if", "so",
}


@dataclass
class PreprocessedText:
    raw_text: str
    normalized_text: str
    analysis_text: str  # Cleaned prose (quotes/code preserved if text would become too short)
    segments: list[str]
    quality: TextQualityReport


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if len(s.strip()) > 3]
    if not parts and text.strip():
        return [text.strip()]
    return parts


def segment_for_providers(text: str, max_chars_per_segment: int = 1000, max_segments: int = 3) -> list[str]:
    """
    Splits long text into evenly spaced sentence-aligned windows so cloud providers
    with ~1000-char limits evaluate beginning, middle, and end instead of truncating.
    """
    clean = text.strip()
    if len(clean) <= max_chars_per_segment:
        return [clean] if clean else []

    if max_segments <= 1:
        return [clean[:max_chars_per_segment]]

    segments: list[str] = []
    n = len(clean)
    # Sample start, middle, and end windows aligned to word boundaries
    anchors = [0, max(0, (n - max_chars_per_segment) // 2), max(0, n - max_chars_per_segment)]
    seen = set()
    for start in anchors[:max_segments]:
        if start > 0:
            ws = clean.find(" ", start)
            if ws != -1 and ws - start < 80:
                start = ws + 1
        end = min(n, start + max_chars_per_segment)
        if end < n:
            ws_end = clean.rfind(" ", start, end)
            if ws_end > start + 200:
                end = ws_end
        chunk = clean[start:end].strip()
        if chunk and chunk not in seen:
            seen.add(chunk)
            segments.append(chunk)
    return segments


def preprocess_text(raw_text: str) -> PreprocessedText:
    if raw_text is None or not isinstance(raw_text, str):
        report = TextQualityReport(
            valid=False, word_count=0, char_count=0, sentence_count=0,
            english_confidence=0.0, language_supported=False, detected_language="none",
            quote_ratio=0.0, code_ratio=0.0, invisible_char_count=0,
            evidence_level="Insufficient", rejection_reason="Input must be a non-empty text string."
        )
        return PreprocessedText("", "", "", [], report)

    if len(raw_text) > MAX_TEXT_CHARS:
        raw_text = raw_text[:MAX_TEXT_CHARS]

    invisible_matches = _INVISIBLE_CHARS_RE.findall(raw_text)
    invisible_count = len(invisible_matches)

    normalized = unicodedata.normalize("NFKC", raw_text)
    normalized = _INVISIBLE_CHARS_RE.sub("", normalized)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()

    char_count = len(normalized)
    words = re.findall(r"\S+", normalized)
    word_count = len(words)

    if word_count == 0:
        report = TextQualityReport(
            valid=False, word_count=0, char_count=0, sentence_count=0,
            english_confidence=0.0, language_supported=False, detected_language="empty",
            quote_ratio=0.0, code_ratio=0.0, invisible_char_count=invisible_count,
            evidence_level="Insufficient", rejection_reason="No text provided."
        )
        return PreprocessedText(raw_text, normalized, "", [], report)

    sentences = split_sentences(normalized)
    sentence_count = len(sentences)

    # Measure quote and code ratios
    quoted_chars = sum(len(m.group(0)) for m in _QUOTED_SPAN_RE.finditer(normalized))
    code_chars = sum(len(m.group(0)) for m in _CODE_BLOCK_RE.finditer(normalized))
    quote_ratio = min(1.0, quoted_chars / max(1, char_count))
    code_ratio = min(1.0, code_chars / max(1, char_count))

    # Strip long quotes/code blocks for prose analysis only if enough prose remains
    prose = _CODE_BLOCK_RE.sub(" ", normalized)
    prose = _QUOTED_SPAN_RE.sub(" ", prose)
    prose = re.sub(r"\s+", " ", prose).strip()
    analysis_text = prose if len(prose.split()) >= MIN_WORDS else normalized

    # Assess script & English stopword support
    alpha_chars = [c for c in normalized if c.isalpha()]
    latin_alpha = [c for c in alpha_chars if ("a" <= c.lower() <= "z")]
    latin_ratio = len(latin_alpha) / max(1, len(alpha_chars))

    lc_tokens = re.findall(r"\b[a-z']+\b", normalized.lower())
    stop_hits = sum(1 for t in lc_tokens if t in _EN_FUNCTION_WORDS)
    stop_rate = stop_hits / max(1, len(lc_tokens))

    if len(alpha_chars) < 10:
        english_conf = 0.2
    else:
        english_conf = min(1.0, 0.55 * latin_ratio + 0.45 * min(1.0, stop_rate / 0.22))

    language_supported = english_conf >= 0.45 and latin_ratio >= 0.70
    if latin_ratio < 0.50:
        detected_lang = "Non-Latin script (unsupported)"
    elif not language_supported:
        detected_lang = "Non-English or mixed-script text (limited calibration)"
    else:
        detected_lang = "English"

    warnings: list[str] = []
    valid = True
    rejection_reason = None

    if word_count < MIN_WORDS:
        valid = False
        rejection_reason = f"Text is too short ({word_count} words). At least {MIN_WORDS} words are required for analysis."
        evidence_level = "Insufficient"
    else:
        if word_count < LOW_EVIDENCE_WORDS:
            evidence_level = "Low"
            warnings.append(
                f"Short input ({word_count} words): statistical variance is high under {LOW_EVIDENCE_WORDS} words."
            )
        elif word_count < HIGH_EVIDENCE_WORDS:
            evidence_level = "Moderate"
        else:
            evidence_level = "High"

        if not language_supported:
            evidence_level = "Low"
            warnings.append(
                "Input appears non-English or mixed-script. Current stylometric calibration is validated for English prose only."
            )
        if quote_ratio > 0.35:
            warnings.append(
                f"High proportion of quoted text (~{quote_ratio:.0%}); quoted material can affect authorship indicators."
            )
        if code_ratio > 0.35:
            warnings.append(
                f"Significant inline code/markup (~{code_ratio:.0%}); consider using the Source Code tab for code snippets."
            )
        if invisible_count > 3:
            warnings.append(
                f"Detected {invisible_count} zero-width/invisible Unicode characters; stripped during normalization."
            )

    segments = segment_for_providers(analysis_text) if valid else []

    report = TextQualityReport(
        valid=valid,
        word_count=word_count,
        char_count=char_count,
        sentence_count=sentence_count,
        english_confidence=english_conf,
        language_supported=language_supported,
        detected_language=detected_lang,
        quote_ratio=quote_ratio,
        code_ratio=code_ratio,
        invisible_char_count=invisible_count,
        evidence_level=evidence_level,
        warnings=warnings,
        rejection_reason=rejection_reason,
    )

    return PreprocessedText(
        raw_text=raw_text,
        normalized_text=normalized,
        analysis_text=analysis_text,
        segments=segments,
        quality=report,
    )
