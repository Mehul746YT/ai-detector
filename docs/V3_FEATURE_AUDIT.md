# Dutton AI Detector 3.0 — V2 Feature & Shortcut Audit Report

Audited via [v3_feature_audit.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_feature_audit.py) across `3,409` pure English Tier A+B training documents (`1,457` human, `1,952` AI) from `benchmarks/data_v3/train.jsonl` (zero locked-test inspection).

## 1. Weight Balance & Shortcut Summary
- Audited artifact: `detector/v2/model_weights.json` (`dutton-v2-logreg-cal-1.0`).
- **L2 Weight Norms:** Dense stylometric weights `||w_dense||_2 = 2.1446`; 512 hashed n-gram weights `||w_hash||_2 = 1.8415` (`max |w| = 0.278`).
- **Mean Absolute Logit Contributions:** Dense `1.1344`, hashed word/char n-grams `0.1463`.
- Although dense weights carried most of the logit magnitude, **several largest V2 weights had the wrong sign or encoded heavy dataset/domain shortcuts** learned from V2's small `dmitva`/`artem9k` corpus.

## 2. Critical Weight Errors & Domain Shortcuts Discovered

| V2 Feature | `v2_weight` | Human Domain $R^2$ | Within-Domain Cohen's $d$ | Diagnosis |
| :--- | ---: | ---: | ---: | :--- |
| `avg_word_len` | **`-1.0980`** | `0.4998` | **`+1.1769`** | **Sign Inversion + Severe Domain Confounding:** V2 strongly pushed longer words toward Human (`-1.098`), whereas within domains AI uses longer words (`+1.177`), while domain accounts for `50%` of variance. |
| `bigram_repeat_rate` | **`-1.0001`** | `0.3620` | `+0.0099` (`sign_flip=True`) | **Zero True Signal / Pure Domain Shortcut:** `36.2%` domain variance, `~0.01` true within-domain separation, yet weighted `-1.000`. |
| `em_dash_rate` | **`+0.5725`** | `0.0555` | **`-0.1508`** | **Sign Inversion:** Overweighted LLM cliché heuristic on small corpus; across real Enron/news/creative humans, em-dashes correlate slightly *negative* (`-0.15`). |
| `contraction_rate` | **`+0.3215`** | `0.2604` | **`-0.5454`** | **Sign Inversion:** Real humans use contractions more frequently (`-0.545`), yet V2's linear weight pointed positive (`+0.322`). |
| `sent_len_skew` | **`+0.2089`** | `0.1594` | **`-0.5723`** | **Sign Inversion:** Human sentence lengths exhibit heavier right-skew (`-0.572`), opposite V2's sign. |
| `sent_len_mean` | **`-0.4737`** | `0.0174` | `-0.0088` | **Spurious Zero-Signal Weight:** Virtually zero authorship difference (`-0.009`) but heavily weighted. |
| `proper_noun_mid_rate` | `+0.1684` | `0.2307` | `-0.2062` | **Sign Inversion + Topic Shortcut:** Proper nouns vary heavily by domain (news vs abstract) and trend human within domain. |
| `word_len_std` | `+0.4961` | `0.5950` | `+1.3655` | **High Domain Confounding (`R^2=0.595`):** Strong within-domain signal, but requires non-linear/domain-normalized interaction to avoid flagging technical/academic human prose. |
| `abstract_suffix_rate` | `-0.1282` | `0.4072` | `+0.7964` | **Sign Inversion + Domain Confounding:** Technical human abstracts also carry `-tion/-ment/-ity` suffixes (`R^2=0.407`). |

## 3. Top Domain-Consistent Authorship Features (Preserve & Expand in V3)
Features combining strong within-domain separation (`|d_within|`) with low Human domain variance (`dom_R2`):
1. `ai_discourse_rate`: `d_within = +1.0806`, `dom_R2 = 0.0449`, Signal/Domain ratio **`21.61`**
2. `question_exclaim_rate`: `d_within = -0.4216`, `dom_R2 = 0.0275`, ratio **`8.43`** (V2 had wrong `+0.138` sign)
3. `sent_len_cv`: `d_within = -0.9470`, `dom_R2 = 0.1338`, ratio **`7.08`**
4. `sent_len_iqr_ratio`: `d_within = -0.7341`, `dom_R2 = 0.1063`, ratio **`6.90`**
5. `paragraph_len_cv`: `d_within = -0.3388`, `dom_R2 = 0.0440`, ratio **`6.78`**
6. `digit_rate`: `d_within = -0.4947`, `dom_R2 = 0.0771`, ratio **`6.42`** (V2 had wrong `+0.047` sign)
7. `second_person_rate`: `d_within = -0.6015`, `dom_R2 = 0.1417`, ratio **`4.24`**

## 4. Additional V2 Shortcut Sources Fixed in V3
1. **Unmasked Word Unigrams & Bigrams (`512` blake2b hashes):** Hashing raw topic nouns allowed V2 to memorize `dmitva` vs `artem9k` essay vocabulary, inverting `business` (`AUROC = 0.278`) and breaking `creative` (`FPR = 76.7%`). V3 replaces raw word n-grams with **delexicalized syntactic/function-word/morphological skeletons** + strongly regularized character n-grams.
2. **Hard Line-Wrap Splitting (`RAID` abstracts):** Raw line wraps inside technical extracts split single sentences artificially at `\n`, distorting `sent_len_cv` and `sent_start_diversity`. V3 preprocessing normalizes intra-paragraph line breaks before sentence splitting.
3. **Non-English Raw Probability Bleed:** Unsupported Hindi and Punjabi inputs still passed through English linear weights to produce raw scores around `0.78–0.99`. V3 enforces strict neutral calibration (`0.50`) alongside explicit `Inconclusive` abstention for non-English inputs.
