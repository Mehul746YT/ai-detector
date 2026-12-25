"""
AI Detector — Unified Universal Multi-Media Detection Engine (Dutton & Co.)
Supports:
  - Text & Essays (ChatGPT, Claude, Gemini, Llama, Copilot)
  - Images (Midjourney, Stable Diffusion, DALL-E, Flux, Ideogram, Firefly)
  - Source Code (Copilot, Cursor, CodeLlama, ChatGPT)
  - Audio & Voice Clones (ElevenLabs, Bark, RVC, Suno, Udio)
  - Videos & Deepfakes (Sora, Runway Gen-2/3, Pika, Kling, Luma)
  - Documents & Reports (PDF, Word DOCX, TXT)
"""

import dataclasses
import logging
import os
import re
import uuid
from pathlib import Path

from flask import Flask, g, jsonify, render_template, request, send_file

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
PUBLIC_DIR = os.path.join(BASE_DIR, "public")

from detector.text_detector import analyze_text
from detector.image_detector import analyze_image
from detector.audio_detector import analyze_audio
from detector.document_detector import analyze_document
from detector.code_detector import analyze_code
from detector.video_detector import analyze_video
from detector.v2.adapters.local_engine import load_model_artifact
from detector.v2.cache import SlidingWindowRateLimiter
from detector.v2.pipeline import DEFAULT_TEXT_PIPELINE
from detector.v2.reliability import GLOBAL_REGISTRY

logger = logging.getLogger("dutton.detector")

app = Flask(__name__, template_folder=TEMPLATES_DIR, static_folder=PUBLIC_DIR)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MB upload limit
_RATE_LIMITER = SlidingWindowRateLimiter(max_requests=60, window_seconds=60)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".heic"}
AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
DOCUMENT_EXTS = {".pdf", ".docx", ".doc", ".txt", ".md"}
CODE_EXTS = {".py", ".js", ".ts", ".html", ".css", ".java", ".cpp", ".c", ".cs", ".go", ".rs", ".php", ".rb", ".sql", ".sh"}


def _serialize(obj):
    return dataclasses.asdict(obj)


@app.route("/favicon.ico")
def favicon_ico():
    for fav_path in [
        os.path.join(PUBLIC_DIR, "favicon.ico"),
        os.path.join(TEMPLATES_DIR, "favicon.ico")
    ]:
        if os.path.exists(fav_path):
            return send_file(fav_path, mimetype="image/vnd.microsoft.icon")
    return ("", 204)


@app.route("/favicon.png")
def favicon_png():
    for fav_path in [
        os.path.join(PUBLIC_DIR, "favicon.png"),
        os.path.join(PUBLIC_DIR, "favicon-128.png"),
        os.path.join(TEMPLATES_DIR, "favicon.png")
    ]:
        if os.path.exists(fav_path):
            return send_file(fav_path, mimetype="image/png")
    return ("", 204)


@app.route("/favicon.svg")
def favicon_svg():
    svg_path = os.path.join(PUBLIC_DIR, "favicon.svg")
    if os.path.exists(svg_path):
        return send_file(svg_path, mimetype="image/svg+xml")
    return ("", 204)


@app.route("/logo.svg")
def logo_svg():
    svg_path = os.path.join(PUBLIC_DIR, "logo.svg")
    if os.path.exists(svg_path):
        return send_file(svg_path, mimetype="image/svg+xml")
    return ("", 204)


def _client_key() -> str:
    fwd = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    return fwd or request.remote_addr or "unknown"


@app.before_request
def _assign_request_id():
    g.request_id = request.headers.get("X-Request-Id") or f"req_{uuid.uuid4().hex[:12]}"


@app.after_request
def _attach_trace_headers(response):
    req_id = getattr(g, "request_id", None)
    if req_id:
        response.headers["X-Request-Id"] = req_id
    response.headers["X-Detector-Version"] = "2.0"
    return response


@app.errorhandler(413)
def _handle_too_large(_err):
    return jsonify({"error": "Payload exceeds maximum allowed upload size (64 MB).", "request_id": getattr(g, "request_id", None)}), 413


@app.errorhandler(500)
def _handle_internal_error(err):
    logger.error("Unhandled internal error request_id=%s type=%s", getattr(g, "request_id", None), type(err).__name__)
    return jsonify({"error": "Internal server error during analysis.", "request_id": getattr(g, "request_id", None)}), 500


@app.route("/health", methods=["GET"])
def health_check():
    snapshot = GLOBAL_REGISTRY.snapshot()
    open_circuits = [p["provider"] for p in snapshot if p["runtime_health"]["circuit_state"] == "open"]
    model_loaded = load_model_artifact() is not None
    return jsonify({
        "status": "degraded" if open_circuits else "ok",
        "version": "2.0",
        "local_model_loaded": model_loaded,
        "server_hf_configured": bool(os.environ.get("HF_TOKEN")),
        "server_se_configured": bool(os.environ.get("SIGHTENGINE_API_USER") and os.environ.get("SIGHTENGINE_API_SECRET")),
        "open_circuits": open_circuits,
        "provider_count": len(snapshot),
        "request_id": getattr(g, "request_id", None),
    })


@app.route("/api/providers", methods=["GET"])
def api_providers():
    return jsonify({
        "version": "2.0",
        "providers": GLOBAL_REGISTRY.snapshot(),
        "request_id": getattr(g, "request_id", None),
    })


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def catch_all(path):
    if path.startswith(("analyze/", "verify/", "api/")):
        return jsonify({"error": "Endpoint not found or method not allowed", "request_id": getattr(g, "request_id", None)}), 404
    server_hf_configured = bool(os.environ.get("HF_TOKEN"))
    server_se_configured = bool(os.environ.get("SIGHTENGINE_API_USER") and os.environ.get("SIGHTENGINE_API_SECRET"))
    return render_template(
        "index.html",
        server_hf_configured=server_hf_configured,
        server_se_configured=server_se_configured,
    )


def _check_rate_limit():
    if not _RATE_LIMITER.allow(_client_key()):
        return jsonify({
            "error": "Rate limit exceeded (60 requests/min). Please wait briefly before retrying.",
            "request_id": getattr(g, "request_id", None),
        }), 429
    return None


@app.route("/api/v2/analyze/text", methods=["POST"])
def analyze_text_v2_route():
    limited = _check_rate_limit()
    if limited:
        return limited

    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON body; expected object with 'text'.", "request_id": getattr(g, "request_id", None)}), 400

    raw_text = data.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return jsonify({"error": "Field 'text' must be a non-empty string.", "request_id": getattr(g, "request_id", None)}), 400

    hf_token = request.headers.get("X-HF-Token") or data.get("hf_token")
    use_cache = bool(data.get("use_cache", True))
    enable_external = bool(data.get("enable_external", True))

    v2_resp = DEFAULT_TEXT_PIPELINE.analyze(
        raw_text=raw_text,
        hf_token=hf_token if isinstance(hf_token, str) else None,
        use_cache=use_cache,
        enable_external=enable_external,
    )
    payload = v2_resp.to_dict()
    payload["request_id"] = getattr(g, "request_id", payload["request_id"])
    logger.info(
        "text_v2 request_id=%s words=%d class=%s cached=%s ms=%d",
        payload["request_id"], v2_resp.word_count, v2_resp.classification, v2_resp.cached, v2_resp.total_latency_ms
    )
    return jsonify(payload)


@app.route("/analyze/text", methods=["POST"])
def analyze_text_route():
    limited = _check_rate_limit()
    if limited:
        return limited

    data = request.get_json(force=True, silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400

    raw_text = data.get("text", "")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return jsonify({"error": "No text provided for analysis."}), 400

    hf_token = request.headers.get("X-HF-Token") or data.get("hf_token")
    result = analyze_text(raw_text, hf_token=hf_token if isinstance(hf_token, str) else None)
    out = _serialize(result)
    v2_data = out.pop("v2_data", None) or {}
    # Merge rich V2 fields while keeping final_score / verdict / word_count / signals / api_used / api_note / error
    out.update({
        "version": v2_data.get("version", "2.0"),
        "request_id": getattr(g, "request_id", v2_data.get("request_id")),
        "classification": v2_data.get("classification", result.verdict),
        "calibrated_probability": v2_data.get("calibrated_probability"),
        "uncertainty_interval": v2_data.get("uncertainty_interval"),
        "evidence_quality": v2_data.get("evidence_quality"),
        "provider_agreement": v2_data.get("provider_agreement"),
        "quality": v2_data.get("quality"),
        "providers": v2_data.get("providers", []),
        "explanation": v2_data.get("explanation", []),
        "limitations_notice": v2_data.get("limitations_notice"),
        "cached": v2_data.get("cached", False),
        "total_latency_ms": v2_data.get("total_latency_ms"),
    })
    logger.info("text request_id=%s words=%d class=%s", out["request_id"], result.word_count, out["classification"])
    return jsonify(out)


@app.route("/analyze/code", methods=["POST"])
def analyze_code_route():
    limited = _check_rate_limit()
    if limited:
        return limited
    data = request.get_json(force=True, silent=True) or {}
    code = data.get("code", "").strip()
    filename = data.get("filename", "code_snippet.py")
    if not code:
        return jsonify({"error": "No source code provided."}), 400

    result = analyze_code(code, filename)
    return jsonify(_serialize(result))


@app.route("/analyze/media", methods=["POST"])
def analyze_media_route():
    limited = _check_rate_limit()
    if limited:
        return limited
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename."}), 400

    filename = f.filename
    ext = Path(filename).suffix.lower()
    file_bytes = f.read()

    # Extract API credentials if passed by user from web UI
    hf_token = request.headers.get("X-HF-Token") or request.form.get("hf_token")
    sightengine_user = request.headers.get("X-Sightengine-User") or request.form.get("sightengine_user")
    sightengine_secret = request.headers.get("X-Sightengine-Secret") or request.form.get("sightengine_secret")

    # Processed purely in memory; user files are never saved to disk or served publicly.
    public_url = None

    if ext in IMAGE_EXTS:
        result = analyze_image(
            file_bytes,
            filename,
            hf_token=hf_token,
            sightengine_user=sightengine_user,
            sightengine_secret=sightengine_secret
        )
        return jsonify({"media_type": "image", "result": _serialize(result), "public_url": public_url})

    elif ext in AUDIO_EXTS:
        result = analyze_audio(file_bytes, filename, hf_token=hf_token)
        return jsonify({"media_type": "audio", "result": _serialize(result), "public_url": public_url})

    elif ext in VIDEO_EXTS:
        result = analyze_video(
            file_bytes,
            filename,
            hf_token=hf_token,
            sightengine_user=sightengine_user,
            sightengine_secret=sightengine_secret
        )
        return jsonify({"media_type": "video", "result": _serialize(result), "public_url": public_url})

    elif ext in DOCUMENT_EXTS:
        result = analyze_document(file_bytes, filename, hf_token=hf_token)
        return jsonify({"media_type": "document", "result": _serialize(result), "public_url": public_url})

    elif ext in CODE_EXTS:
        code_str = file_bytes.decode("utf-8", errors="replace")
        result = analyze_code(code_str, filename)
        return jsonify({"media_type": "code", "result": _serialize(result), "public_url": public_url})

    else:
        try:
            result = analyze_image(
                file_bytes,
                filename,
                hf_token=hf_token,
                sightengine_user=sightengine_user,
                sightengine_secret=sightengine_secret
            )
            return jsonify({"media_type": "image", "result": _serialize(result), "public_url": public_url})
        except Exception:
            return jsonify({"error": f"Unsupported media format '{ext}'."}), 400


_GENERIC_FILENAME_PATTERN = re.compile(
    r"^(whatsapp\s*(?:image|video)|img[_\-\s\.]|image[_\-\s\.]|photo[_\-\s\.]|pic[_\-\s\.]|screenshot[_\-\s\.]|screen\s*shot|snip|pxl[_\-\s\.]|dsc[_\-\s\.]|dscn|sam[_\-\s\.]|mov[_\-\s\.]|vid[_\-\s\.]|video[_\-\s\.]|download[_\-\s\.]?\d*|unnamed|file|\d{6,}|\b[0-9a-f]{8,}\b)",
    re.IGNORECASE,
)


def _is_generic_query(q_str: str) -> bool:
    if not q_str:
        return True
    cleaned = q_str.strip()
    if _GENERIC_FILENAME_PATTERN.search(cleaned):
        return True
    if re.match(r"^[\d\s_\.\-]+$", cleaned):
        return True
    return False


@app.route("/verify/reverse", methods=["POST"])
def verify_reverse_route():
    """
    In-website reverse search verification engine.
    Fetches real matches, encyclopedic records, and archival media
    directly within the website UI without redirecting users away.
    """
    import requests
    data = request.get_json(force=True, silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "No query provided."}), 400

    if _is_generic_query(query):
        return jsonify({
            "query": query,
            "is_generic_filename": True,
            "total_matches": 0,
            "results": [],
            "message": "Generic device/messenger filename detected ('" + query + "'). Direct visual reverse image search engines (Google Lens, Yandex, TinEye) are required to match exact image pixels."
        })

    q = requests.utils.quote(query)
    results = []

    # 1. Wikipedia Knowledge & Media Verification
    try:
        url = f"https://en.wikipedia.org/w/api.php?action=query&generator=search&gsrsearch={q}&prop=extracts|pageimages|info&inprop=url&exintro=1&explaintext=1&exchars=240&piprop=thumbnail&pithumbsize=360&format=json&gsrlimit=4"
        r = requests.get(url, headers={"User-Agent": "DuttonCoForensics/1.0"}, timeout=5)
        if r.status_code == 200:
            pages = r.json().get("query", {}).get("pages", {})
            for pid, p in pages.items():
                results.append({
                    "title": p.get("title", ""),
                    "snippet": p.get("extract", ""),
                    "thumbnail": p.get("thumbnail", {}).get("source"),
                    "url": p.get("fullurl"),
                    "source": "Wikipedia",
                    "badge": "WIKIPEDIA"
                })
    except Exception:
        pass

    # 2. Wikimedia Commons Public Visual Media Archive
    try:
        url = f"https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrsearch={q}&gsrnamespace=6&prop=imageinfo&iiprop=url|size|extmetadata&format=json&gsrlimit=4"
        r = requests.get(url, headers={"User-Agent": "DuttonCoForensics/1.0"}, timeout=5)
        if r.status_code == 200:
            pages = r.json().get("query", {}).get("pages", {})
            for pid, p in pages.items():
                ii = p.get("imageinfo", [{}])[0]
                results.append({
                    "title": p.get("title", "").replace("File:", ""),
                    "snippet": f"Archived media ({ii.get('width', 0)}x{ii.get('height', 0)} px)",
                    "thumbnail": ii.get("url"),
                    "url": ii.get("descriptionurl") or ii.get("url"),
                    "source": "Wikimedia Commons",
                    "badge": "COMMONS"
                })
    except Exception:
        pass

    # 3. Internet Archive Media & Footage Records
    try:
        url = f"https://archive.org/advancedsearch.php?q={q}&fl[]=identifier,title,description,mediatype&rows=4&output=json"
        r = requests.get(url, headers={"User-Agent": "DuttonCoForensics/1.0"}, timeout=5)
        if r.status_code == 200:
            docs = r.json().get("response", {}).get("docs", [])
            for d in docs:
                ident = d.get("identifier")
                results.append({
                    "title": d.get("title") or ident,
                    "snippet": (d.get("description") or "")[:150],
                    "thumbnail": f"https://archive.org/services/img/{ident}",
                    "url": f"https://archive.org/details/{ident}",
                    "source": "Internet Archive",
                    "badge": "ARCHIVE.ORG"
                })
    except Exception:
        pass

    return jsonify({
        "query": query,
        "is_generic_filename": False,
        "total_matches": len(results),
        "results": results
    })


if __name__ == "__main__":
    print("=" * 65)
    print("  Dutton & Co. Universal AI Detection Suite")
    print("  Text | Images | Code | Audio | Video | Documents")
    print("  Active at: http://127.0.0.1:5000")
    print("=" * 65)
    app.run(debug=False, host="127.0.0.1", port=5000)
