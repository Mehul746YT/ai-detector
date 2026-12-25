"""
Curates strictly separated, deduplicated Train, Calibration, and Held-Out Test datasets
for Dutton AI Detector 2.0 from verified open sources:
  1. dmitva/human_ai_generated_text (paired essays, varied student proficiency + AI)
  2. artem9k/ai-text-detection-pile (articles, blogs, human/AI completions)
  3. Wikipedia REST/Query API (clean encyclopedic human articles)
  4. arXiv Query API (clean scientific/technical human abstracts)

Splits use disjoint offset ranges and global SHA-256 deduplication to prevent data leakage.
"""

import hashlib
import json
import os
import random
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests

OUT_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT_DIR, exist_ok=True)


def _norm_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def _clean_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.strip())


def fetch_hf_rows(dataset: str, offset: int, length: int) -> list[dict[str, Any]]:
    offsets = []
    pos = offset
    rem = length
    while rem > 0:
        b = min(100, rem)
        offsets.append((pos, b))
        pos += b
        rem -= b

    def _one(args: tuple[int, int]) -> list[dict[str, Any]]:
        p, b = args
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config=default&split=train&offset={p}&length={b}"
        )
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=12)
                if r.status_code == 200:
                    data = r.json()
                    return [item["row"] for item in data.get("rows", [])]
                time.sleep(0.4 * (attempt + 1))
            except Exception:
                time.sleep(0.4 * (attempt + 1))
        return []

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for chunk in pool.map(_one, offsets):
            rows.extend(chunk)
    return rows


def fetch_wikipedia_extracts(titles: list[str]) -> list[dict[str, Any]]:
    def _one(title: str) -> list[dict[str, Any]]:
        url = (
            "https://en.wikipedia.org/w/api.php"
            f"?action=query&titles={requests.utils.quote(title)}&prop=extracts&explaintext=1&exintro=0&format=json"
        )
        try:
            r = requests.get(url, headers={"User-Agent": "DuttonCoBenchmark/2.0"}, timeout=8)
            if r.status_code == 200:
                pages = r.json().get("query", {}).get("pages", {})
                res = []
                for p in pages.values():
                    ext = _clean_text(p.get("extract", ""))
                    words = ext.split()
                    if len(words) >= 80:
                        snippet = " ".join(words[: min(len(words), 280)])
                        res.append({
                            "text": snippet,
                            "label": 0,
                            "category": "article_informative",
                            "source": f"wikipedia:{p.get('title', title)}",
                            "proficiency": "editorial_standard",
                        })
                return res
        except Exception:
            pass
        return []

    out = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for res in pool.map(_one, titles):
            out.extend(res)
    return out


def fetch_arxiv_abstracts(query: str, start: int, count: int) -> list[dict[str, Any]]:
    url = f"http://export.arxiv.org/api/query?search_query={query}&start={start}&max_results={count}"
    out = []
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            root = ET.fromstring(r.text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns):
                summary = entry.findtext("atom:summary", default="", namespaces=ns)
                clean = _clean_text(re.sub(r"\s+", " ", summary))
                if len(clean.split()) >= 60:
                    out.append({
                        "text": clean,
                        "label": 0,
                        "category": "technical_scientific",
                        "source": f"arxiv:{query}",
                        "proficiency": "academic_technical",
                    })
    except Exception:
        pass
    return out


def _make_short(text: str, min_w: int = 18, max_w: int = 44) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    acc = []
    total = 0
    for s in sents:
        w = len(s.split())
        if total + w <= max_w or total < min_w:
            acc.append(s)
            total += w
        if total >= min_w:
            break
    joined = " ".join(acc).strip()
    if len(joined.split()) > max_w + 8:
        joined = " ".join(joined.split()[:max_w]) + "."
    return joined


def _simulate_human_edited_ai(text: str, rng: random.Random) -> str:
    """Applies realistic light human editing (contractions + removing cliché openers)."""
    out = text
    replacements = [
        (r"\bIt is important to note that\b", "Notably,"),
        (r"\bIt is worth noting that\b", "Worth mentioning,"),
        (r"\bIn conclusion,\b", "Overall,"),
        (r"\bFurthermore,\b", "Also,"),
        (r"\bMoreover,\b", "Plus,"),
        (r"\bAdditionally,\b", "On top of that,"),
        (r"\bdo not\b", "don't"),
        (r"\bcannot\b", "can't"),
        (r"\bit is\b", "it's"),
        (r"\bwill not\b", "won't"),
    ]
    for pat, rep in replacements:
        if rng.random() < 0.7:
            out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return out


def _wrap_with_quote(text: str, is_human: bool) -> str:
    quote = (
        '"Public education systems must adapt gradually as technology evolves, balancing practical skills with foundational reasoning," '
        'wrote the committee in its annual review.'
    )
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sents) >= 2:
        return f"{sents[0]} {quote} {' '.join(sents[1:])}"
    return f"{quote} {text}"


def _make_ai_assisted_human(text: str) -> str:
    """Simulates human draft with an AI-style polishing summary sentence appended."""
    polish = (
        " Ultimately, balancing these considerations requires a thoughtful approach that fosters long-term progress "
        "and ensures meaningful outcomes for everyone involved."
    )
    return text.strip() + polish


def _write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(20261225)
    seen_hashes: set[str] = set()

    def register(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept = []
        for r in rows:
            t = _clean_text(r["text"])
            if len(t.split()) < 15:
                continue
            h = _norm_hash(t)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            r["text"] = t
            r["word_count"] = len(t.split())
            r["text_sha256"] = h[:16]
            kept.append(r)
        return kept

    print("Fetching paired essays from dmitva/human_ai_generated_text...")
    dmitva_train = fetch_hf_rows("dmitva/human_ai_generated_text", offset=0, length=450)
    dmitva_cal = fetch_hf_rows("dmitva/human_ai_generated_text", offset=5000, length=160)
    dmitva_test = fetch_hf_rows("dmitva/human_ai_generated_text", offset=10000, length=320)

    print("Fetching articles/completions from artem9k/ai-text-detection-pile...")
    artem_train_h = fetch_hf_rows("artem9k/ai-text-detection-pile", offset=10000, length=350)
    artem_train_a = fetch_hf_rows("artem9k/ai-text-detection-pile", offset=1100000, length=350)
    artem_cal_h = fetch_hf_rows("artem9k/ai-text-detection-pile", offset=50000, length=120)
    artem_cal_a = fetch_hf_rows("artem9k/ai-text-detection-pile", offset=1200000, length=120)
    artem_test_h = fetch_hf_rows("artem9k/ai-text-detection-pile", offset=100000, length=240)
    artem_test_a = fetch_hf_rows("artem9k/ai-text-detection-pile", offset=1300000, length=240)

    print("Fetching Wikipedia & arXiv human reference articles...")
    wiki_train_titles = [
        "Industrial Revolution", "Photosynthesis", "Roman Republic", "Plate tectonics",
        "Steam engine", "Penicillin", "Renaissance", "Printing press",
        "Cryptography", "Solar System", "Oceanography", "Microprocessor",
        "World Health Organization", "Apollo 11", "DNA", "Botany",
        "Metallurgy", "Hydroelectricity", "Meteorology", "Cartography",
        "Telegraphy", "Vaccination", "Rail transport", "Semiconductor",
        "Architecture", "Astronomy", "Economics", "Geology",
        "Linguistics", "Jurisprudence",
    ]
    wiki_cal_titles = [
        "Thermodynamics", "Electromagnetism", "Civil engineering", "Optics",
        "Fermentation", "Volcano", "Glacier", "Telescope",
        "Antibiotics", "Navigation", "Clockwork", "Battery (electricity)",
    ]
    wiki_test_titles = [
        "Agricultural revolution", "Atmospheric pressure", "Bridge", "Calculus",
        "Coral reef", "Democracy", "Ecology", "Fossil fuel",
        "Gravity", "Human nutrition", "Internal combustion engine", "Jet engine",
        "Kinetic energy", "Library of Alexandria", "Magnetic field", "Nitrogen cycle",
        "Osmosis", "Periodic table", "Quantum mechanics", "Radar",
        "Satellite", "Transistor", "Urbanization", "Volcanology",
        "Water cycle", "X-ray", "Yeast", "Zoology",
        "Public health", "Supply chain",
    ]

    wiki_train = fetch_wikipedia_extracts(wiki_train_titles)
    wiki_cal = fetch_wikipedia_extracts(wiki_cal_titles)
    wiki_test = fetch_wikipedia_extracts(wiki_test_titles)

    arxiv_train = fetch_arxiv_abstracts("cat:cs.AI", 0, 80) + fetch_arxiv_abstracts("cat:physics.soc-ph", 0, 40)
    arxiv_cal = fetch_arxiv_abstracts("cat:cs.AI", 200, 35) + fetch_arxiv_abstracts("cat:q-bio.NC", 0, 20)
    arxiv_test = fetch_arxiv_abstracts("cat:cs.CL", 400, 60) + fetch_arxiv_abstracts("cat:physics.app-ph", 100, 40)

    def convert_dmitva(rows: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        out = []
        for idx, r in enumerate(rows):
            instr = str(r.get("instructions", "")).lower()
            cat = "formal_persuasive" if ("persuasive" in instr or "debate" in instr) else "academic_essay"
            h_txt = str(r.get("human_text", ""))
            a_txt = str(r.get("ai_text", ""))
            if len(h_txt.split()) >= 35:
                out.append({
                    "text": h_txt, "label": 0, "category": cat,
                    "source": f"dmitva_human:{split_name}:{idx}", "proficiency": "mixed_student",
                })
            if len(a_txt.split()) >= 35:
                out.append({
                    "text": a_txt, "label": 1, "category": cat,
                    "source": f"dmitva_ai:{split_name}:{idx}", "model": "llm_essay_corpus",
                })
        return out

    def convert_artem(rows: list[dict[str, Any]], expected_src: str, split_name: str) -> list[dict[str, Any]]:
        out = []
        lbl = 0 if expected_src == "human" else 1
        for idx, r in enumerate(rows):
            if str(r.get("source", "")).lower() != expected_src:
                continue
            txt = str(r.get("text", ""))
            wc = len(txt.split())
            if wc < 40:
                continue
            # Truncate overly long 1000+ word articles to realistic 250-450 word samples
            if wc > 450:
                txt = " ".join(txt.split()[:400])
            cat = "informal_conversational" if ("I " in txt and wc < 180) else "article_informative"
            out.append({
                "text": txt, "label": lbl, "category": cat,
                "source": f"artem9k_{expected_src}:{split_name}:{r.get('id', idx)}",
            })
        return out

    # Build Train Split
    train_raw = (
        convert_dmitva(dmitva_train, "train")
        + convert_artem(artem_train_h, "human", "train")
        + convert_artem(artem_train_a, "ai", "train")
        + wiki_train
        + arxiv_train
    )
    train_rows = register(train_raw)
    # Balance Train Split
    tr_h = [r for r in train_rows if r["label"] == 0]
    tr_a = [r for r in train_rows if r["label"] == 1]
    n_tr = min(len(tr_h), len(tr_a))
    rng.shuffle(tr_h)
    rng.shuffle(tr_a)
    train_final = tr_h[:n_tr] + tr_a[:n_tr]
    rng.shuffle(train_final)

    # Build Calibration Split
    cal_raw = (
        convert_dmitva(dmitva_cal, "cal")
        + convert_artem(artem_cal_h, "human", "cal")
        + convert_artem(artem_cal_a, "ai", "cal")
        + wiki_cal
        + arxiv_cal
    )
    cal_rows = register(cal_raw)
    c_h = [r for r in cal_rows if r["label"] == 0]
    c_a = [r for r in cal_rows if r["label"] == 1]
    n_cal = min(len(c_h), len(c_a), 200)
    rng.shuffle(c_h)
    rng.shuffle(c_a)
    cal_final = c_h[:n_cal] + c_a[:n_cal]
    rng.shuffle(cal_final)

    # Build Held-Out 1000-Sample Test Benchmark (500 Human + 500 AI across all requested categories)
    test_dmitva = convert_dmitva(dmitva_test, "test")
    test_art_h = convert_artem(artem_test_h, "human", "test")
    test_art_a = convert_artem(artem_test_a, "ai", "test")

    test_pool_h = register([r for r in test_dmitva if r["label"] == 0] + test_art_h + wiki_test + arxiv_test)
    test_pool_a = register([r for r in test_dmitva if r["label"] == 1] + test_art_a)

    # Carve distinct slices from test_pool_h and test_pool_a without reusing text across categories
    rng.shuffle(test_pool_h)
    rng.shuffle(test_pool_a)

    # Separate Wikipedia & arXiv cleanly first so technical/article buckets stay populated
    test_tech_h = [r for r in test_pool_h if r["category"] == "technical_scientific"][:60]
    test_wiki_h = [r for r in test_pool_h if "wikipedia" in r["source"]][:30]
    used_sources = {r["source"] for r in test_tech_h + test_wiki_h}
    rem_h = [r for r in test_pool_h if r["source"] not in used_sources]

    # Allocate 500 Human across categories
    h_short = []
    for r in rem_h[:50]:
        st = _make_short(r["text"])
        if len(st.split()) >= 15:
            h_short.append({**r, "text": st, "word_count": len(st.split()), "category": "short_text"})
    rem_h = rem_h[50:]

    h_quoted = [{**r, "text": _wrap_with_quote(r["text"], True), "category": "quoted_text"} for r in rem_h[:40]]
    rem_h = rem_h[40:]

    h_assisted = [{**r, "text": _make_ai_assisted_human(r["text"]), "category": "ai_assisted_human", "is_hybrid": True} for r in rem_h[:30]]
    rem_h = rem_h[30:]

    h_long = [{**r, "category": "long_text"} for r in rem_h if r["word_count"] >= 220][:60]
    used_long = {r["source"] for r in h_long}
    rem_h = [r for r in rem_h if r["source"] not in used_long]

    # Combine remaining human essays/articles/informal up to 500
    base_h = test_tech_h + test_wiki_h + h_short + h_quoted + h_assisted + h_long
    needed_h = 500 - len(base_h)
    base_h += rem_h[:max(0, needed_h)]
    test_h_final = base_h[:500]

    # Allocate 500 AI across matching categories
    a_short = []
    for r in test_pool_a[:50]:
        st = _make_short(r["text"])
        if len(st.split()) >= 15:
            a_short.append({**r, "text": st, "word_count": len(st.split()), "category": "short_text"})
    rem_a = test_pool_a[50:]

    a_quoted = [{**r, "text": _wrap_with_quote(r["text"], False), "category": "quoted_text"} for r in rem_a[:40]]
    rem_a = rem_a[40:]

    a_edited = [{**r, "text": _simulate_human_edited_ai(r["text"], rng), "category": "human_edited_ai", "is_hybrid": True} for r in rem_a[:50]]
    rem_a = rem_a[50:]

    a_long = [{**r, "category": "long_text"} for r in rem_a if r["word_count"] >= 200][:60]
    used_a_long = {r["source"] for r in a_long}
    rem_a = [r for r in rem_a if r["source"] not in used_a_long]

    base_a = a_short + a_quoted + a_edited + a_long
    needed_a = 500 - len(base_a)
    base_a += rem_a[:max(0, needed_a)]
    test_a_final = base_a[:500]

    test_final = test_h_final + test_a_final
    rng.shuffle(test_final)

    for i, r in enumerate(train_final):
        r["sample_id"] = f"tr_{i:04d}"
    for i, r in enumerate(cal_final):
        r["sample_id"] = f"cal_{i:04d}"
    for i, r in enumerate(test_final):
        r["sample_id"] = f"tst_{i:04d}"

    _write_jsonl(os.path.join(OUT_DIR, "train_split.jsonl"), train_final)
    _write_jsonl(os.path.join(OUT_DIR, "calibration_split.jsonl"), cal_final)
    _write_jsonl(os.path.join(OUT_DIR, "test_benchmark.jsonl"), test_final)

    print(f"Saved train_split.jsonl: {len(train_final)} rows (H={sum(1 for r in train_final if r['label']==0)}, A={sum(1 for r in train_final if r['label']==1)})")
    print(f"Saved calibration_split.jsonl: {len(cal_final)} rows (H={sum(1 for r in cal_final if r['label']==0)}, A={sum(1 for r in cal_final if r['label']==1)})")
    print(f"Saved test_benchmark.jsonl: {len(test_final)} rows (H={sum(1 for r in test_final if r['label']==0)}, A={sum(1 for r in test_final if r['label']==1)})")


if __name__ == "__main__":
    main()
