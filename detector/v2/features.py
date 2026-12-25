"""
Dutton AI Detector 2.0 — Feature Extraction Engine
Extracts 24 continuous stylometric/structural features plus 512 hashed
word/character n-gram features using pure Python + NumPy (no heavy ML deps).
"""

import hashlib
import math
import re
from collections import Counter
from typing import Any

import numpy as np

from detector.v2.preprocessing import split_sentences

HASH_DIM = 512

DENSE_FEATURE_NAMES = [
    "word_count_log",
    "avg_word_len",
    "word_len_std",
    "ttr_root",
    "hapax_ratio",
    "sent_len_mean",
    "sent_len_cv",
    "sent_len_skew",
    "sent_len_iqr_ratio",
    "sent_start_diversity",
    "first_person_rate",
    "second_person_rate",
    "contraction_rate",
    "em_dash_rate",
    "comma_per_word",
    "semicolon_colon_rate",
    "question_exclaim_rate",
    "digit_rate",
    "proper_noun_mid_rate",
    "abstract_suffix_rate",
    "ai_discourse_rate",
    "trigram_repeat_rate",
    "bigram_repeat_rate",
    "paragraph_len_cv",
]

_WORD_RE = re.compile(r"\b[a-zA-Z']+\b")
_ALL_TOKEN_RE = re.compile(r"\b[\w']+\b")
_FIRST_PERSON_RE = re.compile(r"\b(?:i|me|my|mine|myself|we|us|our|ours|ourselves)\b", re.IGNORECASE)
_SECOND_PERSON_RE = re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.IGNORECASE)
_CONTRACTIONS_RE = re.compile(
    r"\b(?:\w+n't|i'm|you're|we're|they're|it's|that's|there's|what's|who's|i've|we've|they've|i'll|we'll|i'd|we'd|he's|she's)\b",
    re.IGNORECASE,
)

# Combined legacy + modern LLM discourse & structural phrase patterns
_AI_DISCOURSE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bdelve\b", r"\bfoster\b", r"\bleverage\b", r"\bplethora\b",
        r"\bparamount\b", r"\bshed(?:ding)? light\b", r"\bseamlessly?\b",
        r"\bcomprehensive\b", r"\btailored\b", r"\brobust\b", r"\bsynerg(?:y|istic)\b",
        r"\bpivotal\b", r"\bnuance[ds]?\b", r"\bembark\b", r"\bnavigate\b",
        r"\bunderscores?\b", r"\bfacilitate\b", r"\bintricate\b", r"\bmitigate\b",
        r"\btransformative\b", r"\btapestry\b", r"\bmultifaceted\b", r"\bholistic\b",
        r"\bfurthermore\b", r"\bmoreover\b", r"\badditionally\b", r"\bconsequently\b",
        r"\bin conclusion\b", r"\bto summarize\b", r"\bin summary\b", r"\bultimately\b",
        r"\bit(?:'s| is) (?:worth noting|important to note|crucial|essential|imperative|vital)\b",
        r"\bin today'?s? (?:fast-paced )?(?:world|society|digital age|digital era|landscape)\b",
        r"\bplays? a (?:crucial|pivotal|vital|significant|key) role\b",
        r"\bwide range of\b", r"\bon the other hand\b", r"\bby doing so\b",
        r"\ballowing (?:for|us|individuals|students|people) to\b",
        r"\bwhen it comes to\b", r"\bweigh both\b", r"\bpros and cons\b",
        r"\bnot only\b.{1,50}\bbut also\b", r"\bensure that\b",
        r"\btestament to\b", r"\bparadigm shift\b",
    ]
]


def _stable_hash(token: str) -> tuple[int, int]:
    """Deterministic signed hashing trick index & sign (+1/-1) via blake2b."""
    digest = hashlib.blake2b(token.encode("utf-8", errors="ignore"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % HASH_DIM
    sign = 1 if ((val >> 16) & 1) == 0 else -1
    return idx, sign


_FUNC_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "is", "are", "was", "were", "been", "has", "had", "can", "could",
}


def _windowed_lexical_stats(lc_words: list[str], window: int = 20) -> tuple[float, float]:
    """Length-invariant moving/chunked TTR & hapax ratio (consistent from 15 to 1,000+ words)."""
    n = len(lc_words)
    if n == 0:
        return 0.85, 0.75
    if n <= window:
        c = Counter(lc_words)
        u = len(c)
        return float(u / n), float(sum(1 for v in c.values() if v == 1) / max(1, u))
    step = max(5, window // 2)
    ttrs = []
    haps = []
    for start in range(0, n - window + 1, step):
        chunk = lc_words[start:start + window]
        c = Counter(chunk)
        u = len(c)
        ttrs.append(u / window)
        haps.append(sum(1 for v in c.values() if v == 1) / max(1, u))
    return float(sum(ttrs) / len(ttrs)), float(sum(haps) / len(haps))


def extract_dense_features(text: str) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Returns (24-element float64 vector, human-readable stats dict for explanations).
    """
    clean = text.strip()
    words_raw = _ALL_TOKEN_RE.findall(clean)
    alpha_words = _WORD_RE.findall(clean)
    lc_words = [w.lower() for w in alpha_words]

    wc = max(len(lc_words), 1)
    all_wc = max(len(words_raw), 1)
    char_len = max(len(clean), 1)

    word_lens = np.array([len(w) for w in lc_words], dtype=np.float64) if lc_words else np.array([4.0])
    avg_word_len = float(word_lens.mean())
    word_len_std = float(word_lens.std())

    counts = Counter(lc_words)
    ttr_root, hapax_ratio = _windowed_lexical_stats(lc_words, window=20)
    func_word_rate = float(sum(1 for w in lc_words if w in _FUNC_WORDS) / wc)

    sents = split_sentences(clean)
    sent_lens = np.array([max(1, len(s.split())) for s in sents], dtype=np.float64)
    sent_count = max(len(sents), 1)
    sent_mean = float(sent_lens.mean())
    sent_std = float(sent_lens.std())
    if len(sent_lens) >= 4 and sent_std > 1e-6:
        sent_cv = float(sent_std / (sent_mean + 1e-6))
        sent_skew = float(np.mean(((sent_lens - sent_mean) / sent_std) ** 3))
        q75, q25 = np.percentile(sent_lens, [75, 25])
        sent_iqr_ratio = float((q75 - q25) / (np.median(sent_lens) + 1e-6))
    else:
        # Neutral defaults when sentence count is too small for reliable variance estimation
        sent_cv = 0.42
        sent_skew = 0.25
        sent_iqr_ratio = 0.45

    # Sentence opening diversity
    openers = []
    for s in sents:
        toks = re.findall(r"[a-zA-Z]+", s)
        if toks:
            openers.append(toks[0].lower())
    sent_start_div = float(len(set(openers)) / max(1, len(openers))) if len(openers) >= 3 else 0.85

    fp_count = len(_FIRST_PERSON_RE.findall(clean))
    sp_count = len(_SECOND_PERSON_RE.findall(clean))
    contr_count = len(_CONTRACTIONS_RE.findall(clean))

    first_person_rate = float(fp_count / wc)
    second_person_rate = float(sp_count / wc)
    contraction_rate = float(contr_count / wc)

    em_dashes = len(re.findall(r"—|--|–", clean))
    em_dash_rate = float((em_dashes / wc) * 100.0)
    commas = clean.count(",")
    comma_per_word = float(commas / wc)
    semi_colon = clean.count(";") + clean.count(":")
    semicolon_colon_rate = float((semi_colon / wc) * 100.0)
    q_excl = clean.count("?") + clean.count("!")
    question_exclaim_rate = float(q_excl / sent_count)

    digit_tokens = sum(1 for w in words_raw if any(ch.isdigit() for ch in w))
    digit_rate = float(digit_tokens / all_wc)

    # Proper nouns / capitalized tokens appearing after sentence start
    mid_caps = 0
    for s in sents:
        toks = re.findall(r"\b[A-Za-z][a-zA-Z0-9]*\b", s)
        for t in toks[1:]:
            if t[0].isupper() and t.lower() not in {"i", "i'm", "i've", "i'll", "i'd"}:
                mid_caps += 1
    proper_noun_mid_rate = float(mid_caps / wc)

    abstract_hits = sum(
        1 for w in lc_words
        if len(w) > 5 and re.search(r"(?:tion|ment|ity|ive|ance|ence|ize|ism)$", w)
    )
    abstract_suffix_rate = float(abstract_hits / wc)

    discourse_hits = 0
    matched_markers = []
    for pat in _AI_DISCOURSE_PATTERNS:
        m = pat.search(clean)
        if m:
            discourse_hits += 1
            if len(matched_markers) < 4:
                matched_markers.append(m.group(0).strip())
    ai_discourse_rate = float((discourse_hits / max(wc, 10)) * 100.0)

    if len(lc_words) >= 12:
        bigrams = [f"{lc_words[i]} {lc_words[i+1]}" for i in range(len(lc_words) - 1)]
        bg_c = Counter(bigrams)
        bigram_repeat = float(sum(1 for c in bg_c.values() if c > 1) / max(1, len(bg_c)))

        trigrams = [f"{lc_words[i]} {lc_words[i+1]} {lc_words[i+2]}" for i in range(len(lc_words) - 2)]
        tg_c = Counter(trigrams)
        trigram_repeat = float(sum(1 for c in tg_c.values() if c > 1) / max(1, len(tg_c)))
    else:
        bigram_repeat = 0.0
        trigram_repeat = 0.0

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean) if len(p.strip()) > 25]
    if len(paragraphs) >= 3:
        p_lens = np.array([len(p.split()) for p in paragraphs], dtype=np.float64)
        para_cv = float(p_lens.std() / (p_lens.mean() + 1e-6))
    else:
        para_cv = 0.5

    vec = np.array([
        func_word_rate,
        avg_word_len,
        word_len_std,
        ttr_root,
        hapax_ratio,
        sent_mean,
        sent_cv,
        sent_skew,
        sent_iqr_ratio,
        sent_start_div,
        first_person_rate,
        second_person_rate,
        contraction_rate,
        em_dash_rate,
        comma_per_word,
        semicolon_colon_rate,
        question_exclaim_rate,
        digit_rate,
        proper_noun_mid_rate,
        abstract_suffix_rate,
        ai_discourse_rate,
        trigram_repeat,
        bigram_repeat,
        para_cv,
    ], dtype=np.float64)

    stats = {
        "word_count": len(lc_words),
        "sentence_count": len(sents),
        "sent_cv": sent_cv,
        "sent_mean": sent_mean,
        "ttr_root": ttr_root,
        "first_person_count": fp_count,
        "contraction_count": contr_count,
        "em_dash_count": em_dashes,
        "proper_noun_mid_rate": proper_noun_mid_rate,
        "abstract_suffix_rate": abstract_suffix_rate,
        "discourse_hits": discourse_hits,
        "matched_markers": matched_markers,
        "trigram_repeat": trigram_repeat,
        "char_len": char_len,
    }
    return vec, stats


def extract_hashed_ngram_features(text: str) -> np.ndarray:
    """
    Extracts L2-normalized signed hashed word unigrams, word bigrams,
    and character 4-grams into a fixed 512-dim vector.
    """
    vec = np.zeros(HASH_DIM, dtype=np.float64)
    clean = re.sub(r"\s+", " ", text.lower().strip())
    words = _WORD_RE.findall(clean)

    tokens: list[str] = []
    for w in words[:800]:
        tokens.append("w:" + w)
    for i in range(min(len(words) - 1, 799)):
        tokens.append("b:" + words[i] + "_" + words[i + 1])

    # Character 4-grams (subsampled up to first 2,500 chars for O(1) bounded speed)
    char_slice = clean[:2500]
    for i in range(max(0, len(char_slice) - 3)):
        tokens.append("c:" + char_slice[i:i + 4])

    if not tokens:
        return vec

    counts = Counter(tokens)
    for tok, c in counts.items():
        idx, sign = _stable_hash(tok)
        vec[idx] += sign * (1.0 + math.log(c))

    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return vec


def extract_combined_features(text: str) -> tuple[np.ndarray, dict[str, Any]]:
    dense, stats = extract_dense_features(text)
    hashed = extract_hashed_ngram_features(text)
    return np.concatenate([dense, hashed]), stats
