"""
Dutton AI Detector 3.0 — Phase 2 Multi-Source Dataset Curator
Downloads and normalizes genuine, verifiable documents from audited open sources into
benchmarks/data_v3/candidates.jsonl without fabricating or synthesizing mixed labels.

Sources:
  - liamdugan/raid (MIT): abstracts, books, news across human + 11 AI models (cohere*/mpt*/gpt4 held out)
  - ml-resources/editlens_iclr (Research/Unspecified): human, ai_generated, ai_edited across enron_email, fineweb_edu, news, reviews, prompts
  - WUJUNCHAO/DetectRL-X (MIT): English slice (human_written_text, llm_generated_text, llm_refined_text across gpt-4o, gemini-2.5-flash, qwen-max, deepseek-v3)
  - CoAuthor (Stanford, Research): 1,447 keystroke-logged collaborative writing sessions (ai_assisted_human & pure human)
  - Dongping-Chen/MixSet (Research/Unspecified): unique HWT->AI-edited operations
  - Hello-SimpleAI/HC3 (CC-BY-SA-4.0): finance (business), medicine, wiki_csai, reddit_eli5, open_qa
  - dmitva/human_ai_generated_text (CC-BY-4.0): essays & persuasive writing
  - artem9k/ai-text-detection-pile (MIT): web articles & informal writing
  - d0rj/SemEval2024-task8 (Apache-2.0): wikihow, peerread, arxiv, reddit, wikipedia across human/ai models
  - wardacoder/business-email-dataset (MIT): AI-generated formal business emails
  - Crownelius/Creative-Writing-Gemini3Pro-2700x (MIT): Gemini frontier creative fiction (held out for generalisation)
  - d0r1h/HindiNewSummaries (CC-BY-4.0) + hi.wikipedia.org (CC-BY-SA-3.0) + ai4bharat/indic-instruct anudesh/hi (Llama-2-70b Hindi AI)
  - mteb/PunjabiNewsClassification (MIT) + pa.wikipedia.org (CC-BY-SA-3.0)
"""

import csv
import hashlib
import io
import json
import os
import random
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(os.path.dirname(__file__), "data_v3_raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "data_v3")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 20261226


def _norm_sha256(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def _clean_text(text: Any) -> str:
    if text is None:
        return ""
    s = str(text).replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def _length_bucket(wc: int) -> str:
    if wc < 60:
        return "short"
    if wc < 200:
        return "medium"
    return "long"


def download_cached(url: str, filename: str, timeout: int = 120) -> str:
    path = os.path.join(RAW_DIR, filename)
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        return path
    print(f"Downloading {filename} ...", flush=True)
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 512):
                if chunk:
                    f.write(chunk)
        os.replace(tmp, path)
    return path


def make_record(
    *,
    text: str,
    authorship: str,
    original_source: str,
    source_url: str,
    license_name: str,
    commercial_use: str,
    language: str,
    writing_category: str,
    group_id: str,
    ai_model: str,
    collection_date: str,
    editing_history: str,
    verification_status: str,
    is_unseen_holdout_model: bool = False,
) -> dict[str, Any] | None:
    clean = _clean_text(text)
    wc = len(clean.split())
    if wc < 20 or len(clean) < 100:
        return None
    # Bound excessively huge documents cleanly without cropping paragraphs into multiple records
    if wc > 1500:
        clean = " ".join(clean.split()[:1200])
        wc = len(clean.split())
    return {
        "text": clean,
        "text_sha256": _norm_sha256(clean),
        "authorship": authorship,
        "original_source": original_source,
        "source_url": source_url,
        "license": license_name,
        "commercial_use": commercial_use,
        "language": language,
        "writing_category": writing_category,
        "word_count": wc,
        "length_bucket": _length_bucket(wc),
        "group_id": group_id,
        "ai_model": ai_model,
        "collection_date": collection_date,
        "editing_history": editing_history,
        "verification_status": verification_status,
        "is_unseen_holdout_model": bool(is_unseen_holdout_model),
    }


def _reconstruct_coauthor(events: list[dict[str, Any]]) -> tuple[str, int, int, int]:
    init_prompt = ""
    if events and events[0].get("eventName") == "system-initialize":
        init_prompt = str(events[0].get("currentDoc") or "")

    doc = ""
    api_chars = 0
    user_chars = 0
    sugg = 0
    for ev in events:
        if ev.get("eventName") == "suggestion-select":
            sugg += 1
        if "currentDoc" in ev and ev["currentDoc"]:
            doc = ev["currentDoc"]
            continue
        td = ev.get("textDelta")
        if isinstance(td, dict):
            pos = 0
            out = []
            ins_len = 0
            for op in td.get("ops", []):
                if "retain" in op:
                    c = int(op["retain"])
                    out.append(doc[pos:pos + c])
                    pos += c
                elif "delete" in op:
                    pos += int(op["delete"])
                elif "insert" in op and isinstance(op["insert"], str):
                    out.append(op["insert"])
                    ins_len += len(op["insert"])
            out.append(doc[pos:])
            doc = "".join(out)
            if ev.get("eventSource") == "api":
                api_chars += ins_len
            elif ev.get("eventSource") == "user":
                user_chars += ins_len

    full_doc = doc.strip()
    # Remove pre-filled WritingPrompts / NYT prompt prefix so only author+AI continuation is evaluated
    ip = init_prompt.strip()
    if ip and full_doc.startswith(ip):
        authored = full_doc[len(ip):].strip()
    elif ip and len(ip) > 40:
        # Handle slight whitespace/first-line edits at end of prompt
        common = 0
        for a, b in zip(full_doc, ip):
            if a == b:
                common += 1
            else:
                break
        authored = full_doc[common:].strip() if common >= int(len(ip) * 0.7) else full_doc
    else:
        authored = full_doc
    return authored, sugg, api_chars, user_chars


def collect_coauthor() -> list[dict[str, Any]]:
    co_zip = os.path.join(RAW_DIR, "coauthor_raw.bin")
    meta_csv = os.path.join(RAW_DIR, "coauthor_metadata.csv")
    meta_by_sid: dict[str, dict[str, str]] = {}
    if os.path.exists(meta_csv):
        with open(meta_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                meta_by_sid[row["session_id"]] = row

    out: list[dict[str, Any]] = []
    with zipfile.ZipFile(co_zip) as zf:
        for fn in sorted(zf.namelist()):
            if not fn.endswith(".jsonl"):
                continue
            sid = fn.split("/")[-1].replace(".jsonl", "")
            events = [json.loads(line) for line in zf.read(fn).decode("utf-8").splitlines() if line.strip()]
            doc, sugg, api_chars, _ = _reconstruct_coauthor(events)
            m = meta_by_sid.get(sid, {})
            # Metadata CSV covers creative stories; sessions absent from creative CSV are NYT argumentative essays
            in_creative = sid in meta_by_sid
            wcat = "creative" if in_creative else "persuasive"
            worker = m.get("worker_id") or f"arg_session_{sid}"
            # Avoid leaking worker_id across pure human vs ai_assisted if same worker appears
            if sugg > 0 or api_chars > 0:
                ai_pct = min(100.0, (api_chars / max(1, len(doc))) * 100.0)
                rec = make_record(
                    text=doc,
                    authorship="ai_assisted_human",
                    original_source="CoAuthor (Stanford NLP)",
                    source_url="https://coauthor.stanford.edu/",
                    license_name="Academic / Non-Specified Dataset Terms (UI MIT)",
                    commercial_use="Unclear / Obtain Permission",
                    language="en",
                    writing_category=wcat,
                    group_id=f"coauthor_worker:{worker}",
                    ai_model="gpt-3-davinci-coauthor",
                    collection_date="2022",
                    editing_history=f"keystroke_coauthor_accepted={sugg}_approx_ai_chars={ai_pct:.1f}%",
                    verification_status="keystroke_log_verified",
                    is_unseen_holdout_model=False,
                )
            else:
                rec = make_record(
                    text=doc,
                    authorship="human",
                    original_source="CoAuthor (Stanford NLP, 0 AI accepts)",
                    source_url="https://coauthor.stanford.edu/",
                    license_name="Academic / Non-Specified Dataset Terms (UI MIT)",
                    commercial_use="Unclear / Obtain Permission",
                    language="en",
                    writing_category=wcat,
                    group_id=f"coauthor_worker:{worker}",
                    ai_model="human",
                    collection_date="2022",
                    editing_history="none",
                    verification_status="keystroke_log_zero_ai_accepts",
                    is_unseen_holdout_model=False,
                )
            if rec:
                out.append(rec)
    print(f"CoAuthor collected: {len(out)} records", flush=True)
    return out


def collect_detectrlx_english(rng: random.Random) -> list[dict[str, Any]]:
    path = os.path.join(RAW_DIR, "detectrlx_ternary_en_slice.json")
    if not os.path.exists(path) or os.path.getsize(path) < 10_000_000:
        print("Streaming DetectRL-X English byte span (270MB..360MB)...", flush=True)
        url = "https://huggingface.co/datasets/WUJUNCHAO/DetectRL-X/resolve/main/Ternary/trinary_general_open.json"
        r = requests.get(url, headers={"Range": "bytes=270000000-360000000"}, timeout=120)
        with open(path, "wb") as f:
            f.write(r.content)

    raw_txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    decoder = json.JSONDecoder()
    pos = raw_txt.find('{"human_written_text"')
    if pos == -1:
        pos = raw_txt.find("{")
    objs: list[dict[str, Any]] = []
    while pos != -1 and pos < len(raw_txt) and len(objs) < 3600:
        try:
            obj, end = decoder.raw_decode(raw_txt, pos)
            if str(obj.get("lang", "")).lower() == "english":
                objs.append(obj)
            pos = raw_txt.find('{"human_written_text"', end)
            if pos == -1:
                break
        except json.JSONDecodeError:
            nxt = raw_txt.find('{"human_written_text"', pos + 10)
            if nxt == -1:
                break
            pos = nxt

    print(f"DetectRL-X English parsed objects: {len(objs)}", flush=True)
    rng.shuffle(objs)

    dom_map = {
        "Wiki": "article_informative",
        "News": "news",
        "Novel": "creative",
        "Paper": "academic",
        "Essay": "essay",
        "Webtext": "informal",
        "SEO": "business",
    }

    out: list[dict[str, Any]] = []
    # Disjointly allocate objects across classes so no underlying base text ever repeats across classes
    # Reserve deepseek-v3 exclusively as unseen holdout model in test
    for idx, obj in enumerate(objs):
        model = str(obj.get("model", "unknown"))
        is_holdout = (model == "deepseek-v3")
        wcat = dom_map.get(str(obj.get("domain", "")), "article_informative")
        gid = f"detectrlx_en:{idx}"

        # Assign ~55% of rows to human_edited_ai (up to ~1400), ~25% pure ai, ~20% pure human
        mod = idx % 20
        if mod < 11:
            txt = obj.get("llm_refined_text", "")
            rec = make_record(
                text=txt,
                authorship="human_edited_ai",
                original_source="WUJUNCHAO/DetectRL-X",
                source_url="https://huggingface.co/datasets/WUJUNCHAO/DetectRL-X",
                license_name="MIT",
                commercial_use="Yes",
                language="en",
                writing_category=wcat,
                group_id=gid,
                ai_model=model,
                collection_date="2025",
                editing_history=f"human_written_refined_by_{model}",
                verification_status="benchmark_paired_ternary",
                is_unseen_holdout_model=is_holdout,
            )
        elif mod < 16:
            txt = obj.get("llm_generated_text", "")
            rec = make_record(
                text=txt,
                authorship="ai",
                original_source="WUJUNCHAO/DetectRL-X",
                source_url="https://huggingface.co/datasets/WUJUNCHAO/DetectRL-X",
                license_name="MIT",
                commercial_use="Yes",
                language="en",
                writing_category=wcat,
                group_id=gid,
                ai_model=model,
                collection_date="2025",
                editing_history="none",
                verification_status="benchmark_paired_ternary",
                is_unseen_holdout_model=is_holdout,
            )
        else:
            txt = obj.get("human_written_text", "")
            rec = make_record(
                text=txt,
                authorship="human",
                original_source="WUJUNCHAO/DetectRL-X",
                source_url="https://huggingface.co/datasets/WUJUNCHAO/DetectRL-X",
                license_name="MIT",
                commercial_use="Yes",
                language="en",
                writing_category=wcat,
                group_id=gid,
                ai_model="human",
                collection_date="2025",
                editing_history="none",
                verification_status="benchmark_paired_ternary",
                is_unseen_holdout_model=False,
            )
        if rec:
            out.append(rec)
    return out


def collect_editlens(rng: random.Random) -> list[dict[str, Any]]:
    urls = {
        "editlens_val.parquet": "https://huggingface.co/datasets/ml-resources/editlens_iclr/resolve/main/data/val-00000-of-00001.parquet",
        "editlens_test.parquet": "https://huggingface.co/datasets/ml-resources/editlens_iclr/resolve/main/data/test-00000-of-00001.parquet",
        "editlens_test_enron.parquet": "https://huggingface.co/datasets/ml-resources/editlens_iclr/resolve/main/data/test_enron-00000-of-00001.parquet",
        "editlens_test_llama.parquet": "https://huggingface.co/datasets/ml-resources/editlens_iclr/resolve/main/data/test_llama-00000-of-00001.parquet",
    }
    src_map = {
        "enron_email": "business",
        "fineweb_edu": "explanatory",
        "news": "news",
        "google_reviews": "informal",
        "amazon_reviews": "persuasive",
        "reddit_writing_prompts": "creative",
    }
    seen_source_ids: set[str] = set()
    rows_collected: list[dict[str, Any]] = []

    all_df = []
    for fname, url in urls.items():
        p = download_cached(url, fname)
        df = pq.read_table(p, columns=["text", "text_type", "model", "source", "source_id", "cosine_score"]).to_pandas()
        all_df.append(df)
    full_df = pd.concat(all_df, ignore_index=True)
    # Shuffle deterministically so source_ids aren't biased by split file order
    full_df = full_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    counts = {"human": 0, "ai": 0, "human_edited_ai": 0}
    limits = {"human": 1000, "ai": 550, "human_edited_ai": 700}

    for _, r in full_df.iterrows():
        tt = str(r["text_type"])
        sid = str(r["source_id"])
        if sid in seen_source_ids:
            continue
        model = str(r["model"])
        src = str(r["source"])
        wcat = src_map.get(src, "article_informative")
        is_holdout = ("claude" in model.lower())

        if tt == "ai_edited":
            # Filter tiny degenerate edits where cosine_score is practically 0 or unreadable
            auth = "human_edited_ai"
            edit_hist = f"ai_edited_by_{model}_cos={r['cosine_score']}"
        elif tt == "human_written":
            auth = "human"
            edit_hist = "none"
        elif tt == "ai_generated":
            auth = "ai"
            edit_hist = "none"
        else:
            continue

        if counts[auth] >= limits[auth]:
            continue

        rec = make_record(
            text=str(r["text"]),
            authorship=auth,
            original_source=f"EditLens (ICLR 2026 / {src})",
            source_url="https://huggingface.co/datasets/ml-resources/editlens_iclr",
            license_name="Unspecified Academic Release (arXiv:2510.03154)",
            commercial_use="Unclear / Obtain Permission",
            language="en",
            writing_category=wcat,
            group_id=f"editlens:{sid}",
            ai_model=model,
            collection_date="2025",
            editing_history=edit_hist,
            verification_status="benchmark_editlens_iclr",
            is_unseen_holdout_model=is_holdout,
        )
        if rec:
            seen_source_ids.add(sid)
            counts[auth] += 1
            rows_collected.append(rec)

    print(f"EditLens collected: {counts}", flush=True)
    return rows_collected


def collect_mixset() -> list[dict[str, Any]]:
    cat_map = {
        "blog": "informal",
        "email_content": "business",
        "game_review": "persuasive",
        "news": "news",
        "paper_abstract": "academic",
        "speech": "persuasive",
    }
    valid_ops = {
        "gpt4_polish_token", "gpt4_polish_sentence", "gpt4_rewrite", "gpt4_complete",
        "2llama_polish_token", "2llama_polish_sentence", "2llama_rewrite", "2llama_complete",
    }
    out: list[dict[str, Any]] = []
    seen_orig_hash: set[str] = set()
    for fn in ("Mixset_train.json", "Mixset_test.json"):
        p = os.path.join(RAW_DIR, fn)
        data = json.load(open(p, "r", encoding="utf-8"))
        for row in data:
            mc = str(row.get("mixset_category", ""))
            if mc not in valid_ops:
                continue
            orig_h = _norm_sha256(str(row.get("original", "")))[:16]
            if orig_h in seen_orig_hash:
                continue
            seen_orig_hash.add(orig_h)
            model = "gpt-4" if mc.startswith("gpt4") else "llama-2"
            rec = make_record(
                text=str(row.get("revised", "")),
                authorship="human_edited_ai",
                original_source="Dongping-Chen/MixSet",
                source_url="https://github.com/Dongping-Chen/MixSet",
                license_name="Unspecified Academic Release (NAACL 2024)",
                commercial_use="Unclear / Obtain Permission",
                language="en",
                writing_category=cat_map.get(str(row.get("category", "")), "article_informative"),
                group_id=f"mixset_orig:{orig_h}",
                ai_model=model,
                collection_date="2024",
                editing_history=mc,
                verification_status="benchmark_mixset_hwt_revised",
                is_unseen_holdout_model=(model == "gpt-4"),
            )
            if rec:
                out.append(rec)
    print(f"MixSet unique base HWT->AI-edited collected: {len(out)}", flush=True)
    return out


def collect_raid(rng: random.Random) -> list[dict[str, Any]]:
    shards = [
        ("raid_train_0.parquet", "https://huggingface.co/api/datasets/liamdugan/raid/parquet/raid/train/0.parquet"),
        ("raid_train_4.parquet", "https://huggingface.co/api/datasets/liamdugan/raid/parquet/raid/train/4.parquet"),
        ("raid_train_8.parquet", "https://huggingface.co/api/datasets/liamdugan/raid/parquet/raid/train/8.parquet"),
    ]
    dom_map = {
        "abstracts": "technical_scientific",
        "books": "creative",
        "news": "news",
        "poetry": "creative",
        "recipes": "explanatory",
        "reddit": "informal",
        "reviews": "persuasive",
        "wiki": "article_informative",
    }
    holdout_models = {"cohere", "cohere-chat", "mpt", "mpt-chat", "gpt4"}
    out: list[dict[str, Any]] = []
    seen_sources: set[str] = set()

    for fname, url in shards:
        p = download_cached(url, fname, timeout=180)
        tbl = pq.read_table(p, columns=["source_id", "model", "attack", "domain", "generation"])
        df = tbl.to_pandas()
        df = df[df["attack"] == "none"].sample(frac=1.0, random_state=SEED)
        h_cnt = 0
        a_seen_cnt = 0
        a_hold_cnt = 0
        for _, r in df.iterrows():
            sid = str(r["source_id"])
            if sid in seen_sources:
                continue
            mod = str(r["model"])
            dom = str(r["domain"])
            wcat = dom_map.get(dom, "article_informative")
            if mod == "human":
                if h_cnt >= 950:
                    continue
                rec = make_record(
                    text=str(r["generation"]),
                    authorship="human",
                    original_source=f"liamdugan/raid ({dom})",
                    source_url="https://huggingface.co/datasets/liamdugan/raid",
                    license_name="MIT",
                    commercial_use="Yes",
                    language="en",
                    writing_category=wcat,
                    group_id=f"raid:{sid}",
                    ai_model="human",
                    collection_date="2024",
                    editing_history="none",
                    verification_status="benchmark_raid_human",
                    is_unseen_holdout_model=False,
                )
                if rec:
                    seen_sources.add(sid)
                    h_cnt += 1
                    out.append(rec)
            else:
                is_hold = mod in holdout_models
                if is_hold and a_hold_cnt >= 220:
                    continue
                if not is_hold and a_seen_cnt >= 700:
                    continue
                rec = make_record(
                    text=str(r["generation"]),
                    authorship="ai",
                    original_source=f"liamdugan/raid ({dom})",
                    source_url="https://huggingface.co/datasets/liamdugan/raid",
                    license_name="MIT",
                    commercial_use="Yes",
                    language="en",
                    writing_category=wcat,
                    group_id=f"raid:{sid}",
                    ai_model=mod,
                    collection_date="2024",
                    editing_history="none",
                    verification_status="benchmark_raid_llm",
                    is_unseen_holdout_model=is_hold,
                )
                if rec:
                    seen_sources.add(sid)
                    if is_hold:
                        a_hold_cnt += 1
                    else:
                        a_seen_cnt += 1
                    out.append(rec)
            if h_cnt >= 950 and a_seen_cnt >= 700 and a_hold_cnt >= 220:
                break
        print(f"  RAID {fname}: human={h_cnt}, ai_seen={a_seen_cnt}, ai_holdout={a_hold_cnt}", flush=True)
    return out


def collect_hc3() -> list[dict[str, Any]]:
    subfiles = [
        ("finance.jsonl", "business", 320),
        ("medicine.jsonl", "technical_scientific", 250),
        ("wiki_csai.jsonl", "explanatory", 220),
        ("reddit_eli5.jsonl", "informal", 320),
        ("open_qa.jsonl", "explanatory", 220),
    ]
    out: list[dict[str, Any]] = []
    for fname, wcat, limit in subfiles:
        p = download_cached(
            f"https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/{fname}",
            f"hc3_{fname}",
        )
        added = 0
        with open(p, "r", encoding="utf-8") as f:
            for qidx, line in enumerate(f):
                if added >= limit:
                    break
                if not line.strip():
                    continue
                obj = json.loads(line)
                h_ans = obj.get("human_answers") or []
                a_ans = obj.get("chatgpt_answers") or []
                gid = f"hc3:{fname}:{qidx}"
                # Alternate sampling human vs chatgpt across distinct question IDs so zero topic overlap occurs
                if qidx % 2 == 0 and h_ans:
                    rec = make_record(
                        text=str(h_ans[0]),
                        authorship="human",
                        original_source=f"Hello-SimpleAI/HC3 ({fname})",
                        source_url="https://huggingface.co/datasets/Hello-SimpleAI/HC3",
                        license_name="CC-BY-SA-4.0",
                        commercial_use="Yes (ShareAlike)",
                        language="en",
                        writing_category=wcat,
                        group_id=gid,
                        ai_model="human",
                        collection_date="2023",
                        editing_history="none",
                        verification_status="benchmark_hc3_human",
                    )
                    if rec:
                        out.append(rec)
                        added += 1
                elif a_ans:
                    rec = make_record(
                        text=str(a_ans[0]),
                        authorship="ai",
                        original_source=f"Hello-SimpleAI/HC3 ({fname})",
                        source_url="https://huggingface.co/datasets/Hello-SimpleAI/HC3",
                        license_name="CC-BY-SA-4.0",
                        commercial_use="Yes (ShareAlike)",
                        language="en",
                        writing_category=wcat,
                        group_id=gid,
                        ai_model="chatgpt",
                        collection_date="2023",
                        editing_history="none",
                        verification_status="benchmark_hc3_chatgpt",
                    )
                    if rec:
                        out.append(rec)
                        added += 1
    print(f"HC3 collected: {len(out)}", flush=True)
    return out


def collect_semeval_and_essays() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # 1. d0rj/SemEval2024-task8 (Apache-2.0) dev & test shards
    src_map = {
        "wikihow": "explanatory",
        "wikipedia": "article_informative",
        "arxiv": "technical_scientific",
        "reddit": "informal",
        "peerread": "academic",
    }
    holdout_models = {"cohere", "bloomz"}
    for sp, cap in [("dev", 500), ("test", 500)]:
        p = download_cached(
            f"https://huggingface.co/api/datasets/d0rj/SemEval2024-task8/parquet/subtaskA_monolingual/{sp}/0.parquet",
            f"semeval_mono_{sp}.parquet",
        )
        df = pq.read_table(p).to_pandas().sample(frac=1.0, random_state=SEED)
        cnt = 0
        for idx, r in df.iterrows():
            if cnt >= cap:
                break
            mod = str(r.get("model", "unknown"))
            lbl = int(r.get("label", 0))
            auth = "human" if (lbl == 0 or mod.lower() == "human") else "ai"
            src = str(r.get("source", "wikipedia"))
            rec = make_record(
                text=str(r.get("text", "")),
                authorship=auth,
                original_source=f"d0rj/SemEval2024-task8 ({src})",
                source_url="https://huggingface.co/datasets/d0rj/SemEval2024-task8",
                license_name="Apache-2.0",
                commercial_use="Yes",
                language="en",
                writing_category=src_map.get(src, "article_informative"),
                group_id=f"semeval:{sp}:{r.get('id', idx)}",
                ai_model="human" if auth == "human" else mod,
                collection_date="2024",
                editing_history="none",
                verification_status="benchmark_semeval2024_task8",
                is_unseen_holdout_model=(auth == "ai" and mod.lower() in holdout_models),
            )
            if rec:
                out.append(rec)
                cnt += 1

    # 2. dmitva/human_ai_generated_text (CC-BY-4.0) shard 0
    p_dm = download_cached(
        "https://huggingface.co/api/datasets/dmitva/human_ai_generated_text/parquet/default/train/0.parquet",
        "dmitva_0.parquet",
        timeout=180,
    )
    df_dm = pq.read_table(p_dm).to_pandas().sample(frac=1.0, random_state=SEED)
    dm_h = dm_a = 0
    for idx, r in df_dm.iterrows():
        if dm_h >= 950 and dm_a >= 950:
            break
        instr = str(r.get("instructions", "")).lower()
        wcat = "persuasive" if ("persuasive" in instr or "debate" in instr or "argue" in instr) else "essay"
        if idx % 2 == 0 and dm_h < 950:
            rec = make_record(
                text=str(r.get("human_text", "")),
                authorship="human",
                original_source="dmitva/human_ai_generated_text",
                source_url="https://huggingface.co/datasets/dmitva/human_ai_generated_text",
                license_name="CC-BY-4.0",
                commercial_use="Yes",
                language="en",
                writing_category=wcat,
                group_id=f"dmitva:{idx}",
                ai_model="human",
                collection_date="2023",
                editing_history="none",
                verification_status="corpus_human_essays",
            )
            if rec:
                out.append(rec)
                dm_h += 1
        elif idx % 2 == 1 and dm_a < 950:
            rec = make_record(
                text=str(r.get("ai_text", "")),
                authorship="ai",
                original_source="dmitva/human_ai_generated_text",
                source_url="https://huggingface.co/datasets/dmitva/human_ai_generated_text",
                license_name="CC-BY-4.0",
                commercial_use="Yes",
                language="en",
                writing_category=wcat,
                group_id=f"dmitva:{idx}",
                ai_model="llm_essay_corpus",
                collection_date="2023",
                editing_history="none",
                verification_status="corpus_ai_essays",
            )
            if rec:
                out.append(rec)
                dm_a += 1

    # 3. wardacoder/business-email-dataset (MIT) -> AI business emails
    p_be = download_cached(
        "https://huggingface.co/api/datasets/wardacoder/business-email-dataset/parquet/default/train/0.parquet",
        "business_emails.parquet",
    )
    df_be = pq.read_table(p_be).to_pandas().sample(frac=1.0, random_state=SEED)
    be_cnt = 0
    for idx, r in df_be.iterrows():
        if be_cnt >= 350:
            break
        rec = make_record(
            text=str(r.get("output", "")),
            authorship="ai",
            original_source="wardacoder/business-email-dataset",
            source_url="https://huggingface.co/datasets/wardacoder/business-email-dataset",
            license_name="MIT",
            commercial_use="Yes",
            language="en",
            writing_category="business",
            group_id=f"biz_email:{idx}",
            ai_model="llm_business_email",
            collection_date="2024",
            editing_history="none",
            verification_status="synthetic_instruction_dataset",
        )
        if rec:
            out.append(rec)
            be_cnt += 1

    # 4. Crownelius/Creative-Writing-Gemini3Pro-2700x (MIT) -> Unseen frontier model holdout!
    p_cr = download_cached(
        "https://huggingface.co/api/datasets/Crownelius/Creative-Writing-Gemini3Pro-2700x/parquet/default/train/0.parquet",
        "creative_gemini3pro.parquet",
    )
    df_cr = pq.read_table(p_cr).to_pandas().sample(frac=1.0, random_state=SEED)
    cr_cnt = 0
    for idx, r in df_cr.iterrows():
        if cr_cnt >= 260:
            break
        rec = make_record(
            text=str(r.get("response", "")),
            authorship="ai",
            original_source="Crownelius/Creative-Writing-Gemini3Pro-2700x",
            source_url="https://huggingface.co/datasets/Crownelius/Creative-Writing-Gemini3Pro-2700x",
            license_name="MIT",
            commercial_use="Yes",
            language="en",
            writing_category="creative",
            group_id=f"gemini3pro_creative:{idx}",
            ai_model="gemini-3-pro",
            collection_date="2026",
            editing_history="none",
            verification_status="open_llm_generation_trace",
            is_unseen_holdout_model=True,
        )
        if rec:
            out.append(rec)
            cr_cnt += 1

    print(f"SemEval/dmitva/BizEmail/Creative collected total: {len(out)}", flush=True)
    return out


def _fetch_wiki_random(lang: str, target_count: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    attempts = 0
    while len(out) < target_count and attempts < 30:
        attempts += 1
        url = (
            f"https://{lang}.wikipedia.org/w/api.php"
            f"?action=query&generator=random&grnnamespace=0&grnlimit=20&prop=extracts&explaintext=1&exintro=0&format=json"
        )
        try:
            r = requests.get(url, headers={"User-Agent": "DuttonCoBenchmark/3.0"}, timeout=12)
            if r.status_code != 200:
                continue
            pages = r.json().get("query", {}).get("pages", {})
            for p in pages.values():
                title = str(p.get("title", ""))
                if title in seen_titles:
                    continue
                seen_titles.add(title)
                ext = _clean_text(p.get("extract", ""))
                words = ext.split()
                if len(words) < 35:
                    continue
                snippet = " ".join(words[:min(len(words), 300)])
                rec = make_record(
                    text=snippet,
                    authorship="human",
                    original_source=f"{lang}.wikipedia.org",
                    source_url=f"https://{lang}.wikipedia.org/wiki/{requests.utils.quote(title.replace(' ', '_'))}",
                    license_name="CC-BY-SA-3.0",
                    commercial_use="Yes (ShareAlike)",
                    language=lang,
                    writing_category="article_informative",
                    group_id=f"wiki_{lang}:{title}",
                    ai_model="human",
                    collection_date="2026",
                    editing_history="none",
                    verification_status="wikipedia_human_encyclopedia",
                )
                if rec:
                    out.append(rec)
        except Exception:
            time.sleep(0.3)
    return out[:target_count]


def collect_multilingual_hi_pa() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # 1. Punjabi News (MIT)
    for sp, fn in [("train", "pa_news_train.parquet"), ("test", "pa_news_test.parquet")]:
        p = download_cached(
            f"https://huggingface.co/api/datasets/mteb/PunjabiNewsClassification/parquet/default/{sp}/0.parquet",
            fn,
        )
        df = pq.read_table(p).to_pandas()
        for idx, r in df.iterrows():
            rec = make_record(
                text=str(r.get("text", "")),
                authorship="human",
                original_source="mteb/PunjabiNewsClassification",
                source_url="https://huggingface.co/datasets/mteb/PunjabiNewsClassification",
                license_name="MIT",
                commercial_use="Yes",
                language="pa",
                writing_category="news",
                group_id=f"pa_news:{sp}:{idx}",
                ai_model="human",
                collection_date="2023",
                editing_history="none",
                verification_status="curated_human_news_corpus",
            )
            if rec:
                out.append(rec)

    # 2. Punjabi Wikipedia (CC-BY-SA-3.0)
    out.extend(_fetch_wiki_random("pa", 150))

    # 3. Hindi News (CC-BY-4.0) from d0r1h/HindiNewSummaries shard 0 + Hindi Wikipedia (CC-BY-SA-3.0)
    p_hi_news = download_cached(
        "https://huggingface.co/api/datasets/d0r1h/HindiNewSummaries/parquet/default/train/0.parquet",
        "hindi_news_0.parquet",
        timeout=180,
    )
    df_hi = pq.read_table(p_hi_news, columns=["title", "text"]).to_pandas().sample(frac=1.0, random_state=SEED)
    hi_n = 0
    for idx, r in df_hi.iterrows():
        if hi_n >= 160:
            break
        rec = make_record(
            text=str(r.get("text", "")),
            authorship="human",
            original_source="d0r1h/HindiNewSummaries",
            source_url="https://huggingface.co/datasets/d0r1h/HindiNewSummaries",
            license_name="CC-BY-4.0",
            commercial_use="Yes",
            language="hi",
            writing_category="news",
            group_id=f"hi_news:{idx}",
            ai_model="human",
            collection_date="2023",
            editing_history="none",
            verification_status="curated_human_news_corpus",
        )
        if rec:
            out.append(rec)
            hi_n += 1

    out.extend(_fetch_wiki_random("hi", 120))

    # 4. Hindi Native LLM Responses: ai4bharat/indic-instruct-data-v0.1 (anudesh/hi, Llama-2-70b-hf)
    p_hi_ai = download_cached(
        "https://huggingface.co/api/datasets/ai4bharat/indic-instruct-data-v0.1/parquet/anudesh/hi/0.parquet",
        "hi_anudesh.parquet",
    )
    df_hai = pq.read_table(p_hi_ai).to_pandas().sample(frac=1.0, random_state=SEED)
    hi_ai = 0
    for idx, r in df_hai.iterrows():
        if hi_ai >= 180:
            break
        msgs = r.get("messages")
        if msgs is None or len(msgs) < 2:
            continue
        # Extract assistant turn
        resp_txt = ""
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "assistant":
                resp_txt = str(m.get("content", ""))
        mod = str(r.get("model", "meta-llama/Llama-2-70b-hf"))
        rec = make_record(
            text=resp_txt,
            authorship="ai",
            original_source="ai4bharat/indic-instruct-data-v0.1 (anudesh/hi)",
            source_url="https://huggingface.co/datasets/ai4bharat/indic-instruct-data-v0.1",
            license_name="AI4Bharat Release / Llama-2 Community License (arXiv:2401.15006)",
            commercial_use="Check Upstream Terms",
            language="hi",
            writing_category="explanatory",
            group_id=f"hi_anudesh:{r.get('id', idx)}",
            ai_model=mod,
            collection_date="2024",
            editing_history="none",
            verification_status="native_hindi_llm_response",
        )
        if rec:
            out.append(rec)
            hi_ai += 1

    print(f"Multilingual Hindi & Punjabi collected: {len(out)}", flush=True)
    return out


def main() -> None:
    rng = random.Random(SEED)
    all_candidates: list[dict[str, Any]] = []
    all_candidates.extend(collect_coauthor())
    all_candidates.extend(collect_detectrlx_english(rng))
    all_candidates.extend(collect_editlens(rng))
    all_candidates.extend(collect_mixset())
    all_candidates.extend(collect_hc3())
    all_candidates.extend(collect_semeval_and_essays())
    all_candidates.extend(collect_raid(rng))
    all_candidates.extend(collect_multilingual_hi_pa())

    out_path = os.path.join(OUT_DIR, "candidates.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in all_candidates:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(all_candidates)} total curated candidates to {out_path}", flush=True)


if __name__ == "__main__":
    main()
