"""
Dutton AI Detector 3.0 — Domain-Robust Linguistic & Delexicalized Syntactic Features
Replaces raw content word hashes (which overfit to topic/domain artifacts) with:
  1. 36 interpretable length-invariant stylometric, cadence, entropy & syntactic features
  2. 512 hashed delexicalized function-word/morphological-tag n-grams + light char n-grams
"""

import hashlib
import math
import re
from collections import Counter
from typing import Any

import numpy as np

from benchmarks.v3_research.preprocessing_v3 import split_sentences_v3

HASH_DIM_V3 = 512

DENSE_V3_NAMES = [
    "func_word_rate",
    "avg_word_len",
    "word_len_std",
    "word_len_entropy",
    "ttr_window20",
    "hapax_window20",
    "zipf_long_short_ratio",
    "char_shannon_entropy",
    "sent_len_mean",
    "sent_len_cv",
    "sent_len_skew",
    "sent_len_iqr_ratio",
    "sent_len_entropy",
    "adj_sent_len_jump",
    "adj_sent_jaccard",
    "sent_start_diversity",
    "informal_starter_rate",
    "formal_transition_rate",
    "ai_discourse_rate",
    "modal_hedge_rate",
    "subordinator_rate",
    "passive_be_rate",
    "adverb_ly_rate",
    "abstract_suffix_rate",
    "first_person_rate",
    "second_person_rate",
    "third_person_rate",
    "pronoun_diversity",
    "contraction_rate",
    "comma_per_word",
    "semicolon_colon_rate",
    "question_exclaim_rate",
    "parenthetical_rate",
    "digit_rate",
    "acronym_caps_rate",
    "paragraph_len_cv",
    "list_bullet_rate",
    "split_half_style_shift",
]

_ALL_TOKEN_RE = re.compile(r"\b[\w']+\b")
_WORD_RE = re.compile(r"\b[a-zA-Z']+\b")
_RAW_SYNTAX_TOK_RE = re.compile(r"\w+(?:'\w+)?|[.,!?;:\-—()]")
_FIRST_PERSON_RE = re.compile(r"\b(?:i|me|my|mine|myself|we|us|our|ours|ourselves)\b", re.IGNORECASE)
_SECOND_PERSON_RE = re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.IGNORECASE)
_THIRD_PERSON_RE = re.compile(r"\b(?:he|him|his|she|her|hers|they|them|their|theirs)\b", re.IGNORECASE)
_CONTRACTIONS_RE = re.compile(
    r"\b(?:\w+n't|i'm|you're|we're|they're|it's|that's|there's|what's|who's|i've|we've|they've|i'll|we'll|i'd|we'd|he's|she's|let's|can't|won't)\b",
    re.IGNORECASE,
)
_PASSIVE_BE_RE = re.compile(r"\b(?:is|are|was|were|be|been|being)\s+[a-z]{3,}(?:ed|en)\b", re.IGNORECASE)
_INFORMAL_STARTERS = {"and", "but", "so", "well", "honestly", "actually", "look", "yeah", "hey", "ok", "okay", "meanwhile", "wait"}
_MODALS = {"may", "might", "could", "would", "should", "can", "must", "shall"}
_SUBORDINATORS = {"although", "though", "because", "since", "while", "whereas", "unless", "until", "whenever", "whether"}
_FORMAL_TRANSITIONS = re.compile(
    r"\b(?:furthermore|moreover|additionally|consequently|therefore|nonetheless|nevertheless|ultimately|similarly|conversely|in conclusion|to summarize|in summary)\b",
    re.IGNORECASE,
)

# Grammar & function vocabulary preserved verbatim in syntactic skeletons (topic-agnostic)
_SYNTAX_KEEP_WORDS = {
    "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from", "as", "into",
    "like", "through", "after", "over", "between", "out", "against", "during", "without", "before",
    "under", "around", "among", "is", "are", "was", "were", "be", "been", "being", "am", "have",
    "has", "had", "do", "does", "did", "will", "would", "shall", "should", "may", "might", "must",
    "can", "could", "and", "but", "or", "nor", "for", "yet", "so", "that", "which", "who", "whom",
    "whose", "what", "whatever", "when", "where", "why", "how", "if", "unless", "until", "while",
    "although", "though", "because", "since", "whereas", "whether", "not", "no", "never", "only",
    "just", "also", "even", "still", "very", "too", "more", "most", "much", "many", "some", "any",
    "each", "every", "all", "both", "few", "several", "this", "these", "that", "those", "it", "its",
    "they", "their", "them", "we", "our", "us", "you", "your", "i", "my", "me", "he", "his", "him",
    "she", "her", "there", "here", "then", "now", "well", "such", "own", "same", "other", "another",
    "however", "moreover", "furthermore", "additionally", "therefore", "consequently", "ultimately",
    "crucial", "essential", "significant", "important", "various", "overall", "ensure", "note",
}

_AI_DISCOURSE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bdelve\b", r"\bfoster(?:ing|s)?\b", r"\bleverag(?:e|ing|es)\b", r"\bplethora\b",
        r"\bparamount\b", r"\bshed(?:ding)? light\b", r"\bseamlessly?\b",
        r"\bcomprehensive\b", r"\btailored\b", r"\brobust\b", r"\bsynerg(?:y|istic)\b",
        r"\bpivotal\b", r"\bnuance[ds]?\b", r"\bembark\b", r"\bunderscores?\b",
        r"\bfacilitate[ds]?\b", r"\bintricate\b", r"\bmitigate\b",
        r"\btransformative\b", r"\btapestry\b", r"\bmultifaceted\b", r"\bholistic\b",
        r"\bit(?:'s| is) (?:worth noting|important to note|crucial|essential|imperative|vital)\b",
        r"\bin today'?s? (?:fast-paced )?(?:world|society|digital age|digital era|landscape)\b",
        r"\bplays? a (?:crucial|pivotal|vital|significant|key) role\b",
        r"\bwide range of\b", r"\bnot only\b.{1,50}\bbut also\b",
        r"\btestament to\b", r"\bparadigm shift\b", r"\bstands as a\b",
        r"\bever-evolving\b", r"\bgame[- ]changer\b", r"\bdouble[- ]edged sword\b",
        r"\bdive into\b", r"\bin conclusion\b", r"\bto summarize\b",
    ]
]


def _shannon_entropy(counts: Counter) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        p = c / tot
        if p > 0:
            ent -= p * math.log2(p)
    return float(ent)


def _windowed_lexical_stats(lc_words: list[str], window: int = 20) -> tuple[float, float]:
    n = len(lc_words)
    if n == 0:
        return 0.85, 0.75
    if n <= window:
        c = Counter(lc_words)
        u = len(c)
        return float(u / n), float(sum(1 for v in c.values() if v == 1) / max(1, u))
    step = max(5, window // 2)
    ttrs, haps = [], []
    for i in range(0, n - window + 1, step):
        c = Counter(lc_words[i:i + window])
        u = len(c)
        ttrs.append(u / window)
        haps.append(sum(1 for v in c.values() if v == 1) / max(1, u))
    return float(sum(ttrs) / len(ttrs)), float(sum(haps) / len(haps))


def _stable_hash(token: str) -> tuple[int, int]:
    digest = hashlib.blake2b(token.encode("utf-8", errors="ignore"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % HASH_DIM_V3
    sign = 1 if ((val >> 16) & 1) == 0 else -1
    return idx, sign


def _delex_token(tok: str) -> str:
    if tok in (",",):
        return "<COM>"
    if tok in (".",):
        return "<PER>"
    if tok in ("?", "!"):
        return "<QEX>"
    if tok in (";", ":"):
        return "<SEMI>"
    if tok in ("-", "—", "(", ")"):
        return "<PUN>"
    low = tok.lower()
    if low in _SYNTAX_KEEP_WORDS:
        return "f:" + low
    if tok.isdigit() or any(ch.isdigit() for ch in tok):
        return "<NUM>"
    if tok.isupper() and len(tok) >= 2:
        return "<CAPS>"
    if tok[0].isupper():
        return "<CAP>"
    if re.search(r"(?:tion|ment|ness|ity|ance|ence)$", low):
        return "<N_ABS>"
    if low.endswith("ly") and len(low) > 4:
        return "<ADV_LY>"
    if low.endswith("ing") and len(low) > 5:
        return "<V_ING>"
    if low.endswith("ed") and len(low) > 4:
        return "<V_ED>"
    if len(low) <= 4:
        return "<WS>"
    if len(low) <= 7:
        return "<WM>"
    return "<WL>"


def extract_dense_v3(text: str) -> tuple[np.ndarray, dict[str, Any]]:
    clean = text.strip()
    words_raw = _ALL_TOKEN_RE.findall(clean)
    alpha_words = _WORD_RE.findall(clean)
    lc_words = [w.lower() for w in alpha_words]

    wc = max(len(lc_words), 1)
    all_wc = max(len(words_raw), 1)
    char_len = max(len(clean), 1)

    func_word_rate = float(sum(1 for w in lc_words if w in _SYNTAX_KEEP_WORDS) / wc)
    w_lens = np.array([len(w) for w in lc_words], dtype=np.float64) if lc_words else np.array([4.0])
    avg_word_len = float(w_lens.mean())
    word_len_std = float(w_lens.std())
    word_len_entropy = _shannon_entropy(Counter(int(x) for x in w_lens))

    ttr_w20, hapax_w20 = _windowed_lexical_stats(lc_words, window=20)
    long_w = sum(1 for w in lc_words if len(w) >= 8)
    short_w = sum(1 for w in lc_words if len(w) <= 3)
    zipf_long_short = float(long_w / max(1, short_w + 5))

    alpha_chars = [c.lower() for c in clean if c.isalpha()]
    char_entropy = _shannon_entropy(Counter(alpha_chars)) if alpha_chars else 3.5

    sents = split_sentences_v3(clean)
    sent_lens = np.array([max(1, len(s.split())) for s in sents], dtype=np.float64)
    sent_count = max(len(sents), 1)
    sent_mean = float(sent_lens.mean())
    sent_std = float(sent_lens.std())
    if len(sent_lens) >= 4 and sent_std > 1e-6:
        sent_cv = float(sent_std / (sent_mean + 1e-6))
        sent_skew = float(np.mean(((sent_lens - sent_mean) / sent_std) ** 3))
        q75, q25 = np.percentile(sent_lens, [75, 25])
        sent_iqr_ratio = float((q75 - q25) / (np.median(sent_lens) + 1e-6))
        # Bin sentence length into 5-word buckets for Shannon entropy
        sent_len_entropy = _shannon_entropy(Counter(int(x // 5) for x in sent_lens))
        jumps = [abs(sent_lens[i + 1] - sent_lens[i]) / (max(sent_lens[i], sent_lens[i + 1]) + 1.0) for i in range(len(sent_lens) - 1)]
        adj_sent_len_jump = float(sum(jumps) / len(jumps))
    else:
        sent_cv = 0.42
        sent_skew = 0.25
        sent_iqr_ratio = 0.45
        sent_len_entropy = 1.6
        adj_sent_len_jump = 0.35

    # Adjacent sentence vocabulary Jaccard
    if len(sents) >= 3:
        sent_sets = [set(_WORD_RE.findall(s.lower())) - _SYNTAX_KEEP_WORDS for s in sents[:30]]
        j_vals = []
        for i in range(len(sent_sets) - 1):
            a_s, b_s = sent_sets[i], sent_sets[i + 1]
            if a_s or b_s:
                j_vals.append(len(a_s & b_s) / max(1, len(a_s | b_s)))
        adj_sent_jaccard = float(sum(j_vals) / max(1, len(j_vals)))
    else:
        adj_sent_jaccard = 0.05

    openers = []
    inf_starters = 0
    for s in sents:
        toks = re.findall(r"[a-zA-Z]+", s)
        if toks:
            o = toks[0].lower()
            openers.append(o)
            if o in _INFORMAL_STARTERS:
                inf_starters += 1
    sent_start_div = float(len(set(openers)) / max(1, len(openers))) if len(openers) >= 3 else 0.85
    informal_starter_rate = float(inf_starters / sent_count)

    formal_trans = len(_FORMAL_TRANSITIONS.findall(clean))
    formal_transition_rate = float((formal_trans / max(wc, 10)) * 100.0)

    discourse_hits = 0
    matched_markers = []
    for pat in _AI_DISCOURSE_PATTERNS:
        m = pat.search(clean)
        if m:
            discourse_hits += 1
            if len(matched_markers) < 4:
                matched_markers.append(m.group(0).strip())
    ai_discourse_rate = float((discourse_hits / max(wc, 10)) * 100.0)

    modal_rate = float(sum(1 for w in lc_words if w in _MODALS) / wc)
    subord_rate = float(sum(1 for w in lc_words if w in _SUBORDINATORS) / wc)
    passive_rate = float((len(_PASSIVE_BE_RE.findall(clean)) / max(wc, 10)) * 100.0)
    adverb_ly_rate = float(sum(1 for w in lc_words if len(w) > 4 and w.endswith("ly")) / wc)
    abstract_hits = sum(1 for w in lc_words if len(w) > 5 and re.search(r"(?:tion|ment|ity|ive|ance|ence|ize|ism)$", w))
    abstract_suffix_rate = float(abstract_hits / wc)

    fp_m = _FIRST_PERSON_RE.findall(clean)
    sp_m = _SECOND_PERSON_RE.findall(clean)
    tp_m = _THIRD_PERSON_RE.findall(clean)
    all_prons = [p.lower() for p in fp_m + sp_m + tp_m]
    first_person_rate = float(len(fp_m) / wc)
    second_person_rate = float(len(sp_m) / wc)
    third_person_rate = float(len(tp_m) / wc)
    pronoun_diversity = float(len(set(all_prons)) / max(1, len(all_prons))) if all_prons else 0.5

    contr_count = len(_CONTRACTIONS_RE.findall(clean))
    contraction_rate = float(contr_count / wc)
    comma_per_word = float(clean.count(",") / wc)
    semicolon_colon_rate = float(((clean.count(";") + clean.count(":")) / wc) * 100.0)
    q_excl = clean.count("?") + clean.count("!")
    question_exclaim_rate = float(q_excl / sent_count)
    paren_rate = float(((clean.count("(") + clean.count(")")) / max(wc, 10)) * 100.0)

    digit_tokens = sum(1 for w in words_raw if any(ch.isdigit() for ch in w))
    digit_rate = float(digit_tokens / all_wc)
    acronym_tokens = sum(1 for w in words_raw if len(w) >= 2 and w.isupper() and w.isalpha())
    acronym_caps_rate = float(acronym_tokens / all_wc)

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean) if len(p.strip()) > 25]
    if len(paragraphs) >= 3:
        p_lens = np.array([len(p.split()) for p in paragraphs], dtype=np.float64)
        para_cv = float(p_lens.std() / (p_lens.mean() + 1e-6))
    else:
        para_cv = 0.45

    lines = clean.splitlines()
    bullet_lines = sum(1 for ln in lines if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", ln))
    list_bullet_rate = float(bullet_lines / max(1, len(lines)))

    # Split-half intra-document stylistic divergence (useful for detecting mixed boundaries)
    if len(lc_words) >= 80:
        half = len(clean) // 2
        h1, h2 = clean[:half], clean[half:]
        w1 = _WORD_RE.findall(h1.lower())
        w2 = _WORD_RE.findall(h2.lower())
        aw1 = sum(len(x) for x in w1) / max(1, len(w1))
        aw2 = sum(len(x) for x in w2) / max(1, len(w2))
        f1 = sum(1 for x in w1 if x in _SYNTAX_KEEP_WORDS) / max(1, len(w1))
        f2 = sum(1 for x in w2 if x in _SYNTAX_KEEP_WORDS) / max(1, len(w2))
        c1 = len(_CONTRACTIONS_RE.findall(h1)) / max(1, len(w1))
        c2 = len(_CONTRACTIONS_RE.findall(h2)) / max(1, len(w2))
        split_half_shift = float(abs(aw1 - aw2) * 0.5 + abs(f1 - f2) * 5.0 + abs(c1 - c2) * 20.0)
    else:
        split_half_shift = 0.35

    vec = np.array([
        func_word_rate, avg_word_len, word_len_std, word_len_entropy,
        ttr_w20, hapax_w20, zipf_long_short, char_entropy,
        sent_mean, sent_cv, sent_skew, sent_iqr_ratio, sent_len_entropy,
        adj_sent_len_jump, adj_sent_jaccard, sent_start_div,
        informal_starter_rate, formal_transition_rate, ai_discourse_rate,
        modal_rate, subord_rate, passive_rate, adverb_ly_rate, abstract_suffix_rate,
        first_person_rate, second_person_rate, third_person_rate, pronoun_diversity,
        contraction_rate, comma_per_word, semicolon_colon_rate, question_exclaim_rate,
        paren_rate, digit_rate, acronym_caps_rate, para_cv, list_bullet_rate, split_half_shift,
    ], dtype=np.float64)

    stats = {
        "word_count": len(lc_words),
        "sentence_count": len(sents),
        "sent_cv": sent_cv,
        "discourse_hits": discourse_hits,
        "matched_markers": matched_markers,
        "formal_trans": formal_trans,
        "contraction_count": contr_count,
        "split_half_shift": split_half_shift,
    }
    return vec, stats


def extract_syntactic_hash_v3(text: str) -> np.ndarray:
    """
    Extracts 512-dim L2-normalized signed hashed DELEXICALIZED syntactic n-grams
    (function words + punctuation + morphological tags) alongside downweighted char 3-4 grams.
    Avoids memorizing topic nouns, entities, or source vocabulary.
    """
    vec = np.zeros(HASH_DIM_V3, dtype=np.float64)
    raw_toks = _RAW_SYNTAX_TOK_RE.findall(text)[:600]
    tags = [_delex_token(t) for t in raw_toks]

    syn_tokens: list[str] = []
    # Syntactic unigrams (function words / POS-tags), bigrams, and trigrams
    for tg in tags:
        if tg.startswith("f:") or tg.startswith("<"):
            syn_tokens.append("s1:" + tg)
    for i in range(len(tags) - 1):
        syn_tokens.append("s2:" + tags[i] + "_" + tags[i + 1])
    for i in range(len(tags) - 2):
        syn_tokens.append("s3:" + tags[i] + "_" + tags[i + 1] + "_" + tags[i + 2])

    syn_counts = Counter(syn_tokens)
    for tok, c in syn_counts.items():
        idx, sign = _stable_hash(tok)
        vec[idx] += sign * (1.0 + math.log(c))

    # Downweighted character 4-grams (captures punctuation/suffix flow cleanly without large noun weights)
    char_vec = np.zeros(HASH_DIM_V3, dtype=np.float64)
    clean_slice = re.sub(r"\s+", " ", text.lower().strip())[:1800]
    ch_counts = Counter(clean_slice[i:i + 4] for i in range(max(0, len(clean_slice) - 3)))
    for cg, c in ch_counts.items():
        idx, sign = _stable_hash("c4:" + cg)
        char_vec[idx] += sign * (1.0 + math.log(c))

    syn_norm = float(np.linalg.norm(vec))
    if syn_norm > 1e-9:
        vec /= syn_norm
    ch_norm = float(np.linalg.norm(char_vec))
    if ch_norm > 1e-9:
        vec += 0.35 * (char_vec / ch_norm)

    tot_norm = float(np.linalg.norm(vec))
    if tot_norm > 1e-9:
        vec /= tot_norm
    return vec


def extract_v3_features(text: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    dense, stats = extract_dense_v3(text)
    syn_hash = extract_syntactic_hash_v3(text)
    return dense, syn_hash, stats
