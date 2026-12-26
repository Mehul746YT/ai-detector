# Dutton AI Detector 3.0 — Mixed-Authorship Corpus Report

Phase 2 strictly avoided simulating mixed authorship via heuristic string replacements. Every single mixed-authorship document (`2,000` total) comes from documented empirical or peer-reviewed benchmarks.

## 1. Category 1: Genuinely Human-Written, Subsequently AI-Edited (`human_edited_ai` = `1,000`)

| Source Benchmark | Docs in 10K | Models Used | Domains / Categories | Verification & Grouping |
| :--- | ---: | :--- | :--- | :--- |
| **`EditLens` (`ml-resources/editlens_iclr`)** | **446** | `meta-llama/Llama-3.3-70B-Instruct-Turbo` (`184`), `gpt-4.1-2025-04-14` (`126`), `gemini-2.5-flash` (`109`), **`claude-sonnet-4-20250514` (`27`, Locked Test Holdout)** | `enron_email` (`business`), `fineweb_edu` (`explanatory`), `news`, `amazon_reviews`/`google_reviews` (`persuasive`/`informal`), `reddit_writing_prompts` (`creative`) | Capped at `1` variant per unique `source_id`; unedited `source_text` excluded from other classes |
| **`Dongping-Chen/MixSet`** | **280** | `llama-2` (`2llama_polish_token` — `280` unique HWT originals) | `news`, `email_content`, `paper_abstract`, `game_review`, `blog`, `speech` | Strictly deduplicated by SHA-256 of pre-edit `original` text (`1` sample per base HWT draft) |
| **`WUJUNCHAO/DetectRL-X` (`MIT`)** | **274** | `gemini-2.5-flash` (`107`), `gpt-4o` (`32`), `qwen-max` (`25`), **`deepseek-v3` (`110`, Locked Test Holdout)** | `News`, `Novel` (`creative`) | `llm_refined_text` derived from distinct rows disjoint from `human` / `ai` subsets |
| **Total `human_edited_ai`** | **1,000** | 8+ LLMs (Train/Cal: `600`/`150`; Test: `250` incl. `137` unseen models!) | Business, News, Creative, Persuasive, Informal, Explanatory, Academic | `0` shared `source_id` / `group_id` or `12`-word passage overlap across splits |

## 2. Category 2: Genuinely AI-Assisted Human Writing (`ai_assisted_human` = `1,000`)

| Source Benchmark | Docs in 10K | Assistant Model | Writing Domains | Verification & Author Isolation |
| :--- | ---: | :--- | :--- | :--- |
| **`CoAuthor` (`coauthor.stanford.edu`)** | **1,000** | Interactive GPT-3 (`text-davinci`) inline 5-option suggestions (`11.8` queries/session avg, human-initiated Tab acceptance) | **Creative Writing (`500`):** Reddit WritingPrompts stories<br>**Persuasive/Argumentative (`500`):** New York Times essays | **Keystroke-log verified:** Directly reconstructed from JSONL `textDelta` & `suggestion-select` events confirming `sugg_select >= 1` or `api_chars > 0`; `events[0]` prompt stripped; grouped strictly by `coauthor_worker:<worker_id>` so no writer spans splits |

## 3. Observations & Limitations
- Note that `CoAuthor` captures collaborative human-first drafting *during* writing (`ai_assisted_human`), whereas `EditLens` / `DetectRL-X` / `MixSet` capture *post-hoc* LLM editing/polishing of completed human drafts (`human_edited_ai`).
- All `54` CoAuthor sessions where the writer clicked `0` AI suggestions were isolated cleanly in `human` alongside their `worker_id` split constraint so the model cannot memorize a writer's style across classes.
- Mixed-authorship datasets span English only (`0` Hindi/Punjabi mixed corpora available publicly).
