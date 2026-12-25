# Provider Integration & API Error Handling (Dutton AI Detector 2.0)

## 1. Unified Adapter Schema (`detector/v2/schemas.py`)
Every detection adapter emits a normalized `ProviderResult`:
- `provider`: adapter identifier (e.g. `local_calibrated_v2`, `hf_superannotate`)
- `status`: `success` | `unavailable` | `timeout` | `rate_limited` | `auth_error` | `circuit_open` | `failed`
- `score`: normalized `ai_probability` in `[0.0, 1.0]` (`null` when unavailable/failed)
- `score_type`: explicit raw semantics (`ai_probability`, `human_probability`, `classification_label`, `confidence_score`, `proprietary_risk_score`)
- `model_version`: exact model identifier
- `latency_ms`: measured wall-clock latency
- `segment_scores`: per-window scores for multi-segment inputs
- `error`: sanitized diagnostic string (never includes API keys or tokens)

## 2. Active & Testing Providers

| Provider ID | Modality | Model / Endpoint | Role & Auth |
| :--- | :--- | :--- | :--- |
| `local_calibrated_v2` | Text / Docs | `dutton-v2-logreg-cal-1.0` | Primary offline calibrated engine (always available) |
| `hf_superannotate` | Text / Docs | `SuperAnnotate/ai-detector` via HF Router | Optional ensemble (`HF_TOKEN` / `X-HF-Token`) |
| `hf_fakespot` | Text | `fakespot-ai/roberta-base-ai-text-detection-v1` via HF Router | Secondary ensemble (`HF_TOKEN` / `X-HF-Token`) |
| `sightengine_image` | Image / Frames | `https://api.sightengine.com/1.0/check.json` (`genai`) | Primary image API (`SIGHTENGINE_API_USER` + `SECRET`) |
| `hf_organika_sdxl` | Image | `Organika/sdxl-detector` via HF Router | Testing image diffusion classifier (`HF_TOKEN`) |
| `hf_deepfake_audio` | Audio | `mo-thecreator/Deepfake-audio-detection` via HF Router | Testing deepfake audio classifier (`HF_TOKEN`) |
| `sightengine_video` | Video | `https://api.sightengine.com/1.0/video/check-sync.json` (`genai`) | Dedicated video API (`SIGHTENGINE_API_USER` + `SECRET`) |

## 3. Resilience & Error Handling (`detector/v2/adapters/base.py`)
1. **No Failure-as-Human Fallback:** When credentials are absent, timed out, rate-limited, or malformed, adapters return `score=None` and non-success `status`. If zero providers succeed, the decision engine returns `"Unable to analyse"`.
2. **Timeouts & Retries:** Default timeouts are 7-10s for text/image/audio adapters and 25s for video sync; transient `500/502/503/504`, `429`, timeouts, and network errors retry with exponential backoff + jitter (respecting `Retry-After` headers).
3. **Fail-Fast Auth Errors:** HTTP `401` and `403` never retry and immediately return `status="auth_error"`.
4. **Malformed Responses:** Invalid JSON or unrecognized classification labels return `status="failed"` cleanly without coercing scores.
5. **Circuit Breakers (`detector/v2/reliability.py`):** Three consecutive failures open the circuit for 60 seconds (`status="circuit_open"`), protecting latency and quota during upstream outages.
