# Phase 2: Existing API Integrations Inventory (V1 Baseline)

| Integration | Endpoint | Credentials / Headers | Timeout | Retries / Circuit Breaker | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Hugging Face Text (`SuperAnnotate/ai-detector`) | `https://router.huggingface.co/hf-inference/models/SuperAnnotate/ai-detector` | `HF_TOKEN` env or `X-HF-Token` | 6s | None | Truncates input to `text[:1000]`. |
| Sightengine Image (`genai`) | `https://api.sightengine.com/1.0/check.json` | `SIGHTENGINE_API_USER`, `SIGHTENGINE_API_SECRET` or `X-Sightengine-*` | 10s | None | Sends full image multipart. |
| Hugging Face Image (`Organika/sdxl-detector`) | `https://router.huggingface.co/hf-inference/models/Organika/sdxl-detector` | `HF_TOKEN` or `X-HF-Token` | 10s | None | Testing weight; truncates payload to 1.5 MB. |
| Hugging Face Audio (`mo-thecreator/Deepfake-audio-detection`) | `https://router.huggingface.co/hf-inference/models/mo-thecreator/Deepfake-audio-detection` | `HF_TOKEN` or `X-HF-Token` | 8s | None | Testing weight; truncates payload to 1.5 MB. |
| Sightengine Video (`genai`) | `https://api.sightengine.com/1.0/video/check-sync.json` | `SIGHTENGINE_API_USER`, `SIGHTENGINE_API_SECRET` or `X-Sightengine-*` | 25s | None | Subject to Sightengine video plan availability. |
| Wikipedia Search API | `https://en.wikipedia.org/w/api.php` | None (`User-Agent` header) | 5s | None | Non-AI keyword lookup only. |
| Wikimedia Commons API | `https://commons.wikimedia.org/w/api.php` | None (`User-Agent` header) | 5s | None | Non-AI keyword lookup only. |
| Internet Archive Search API | `https://archive.org/advancedsearch.php` | None (`User-Agent` header) | 5s | None | Non-AI keyword lookup only. |
