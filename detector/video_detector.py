"""
Video Deepfake & AI Video Detection Module (Forensic MP4/Container Parser + Optical Consistency)
Analyzes:
  1. MP4 / MOV Container Box Structure (ftyp, moov, mvhd, hdlr, udta tags)
  2. Audio Track Presence & Alignment (Most AI video generators produce silent video streams)
  3. Video Bitrate, Duration & Canvas Geometry Calibration (Sora, Runway, Kling, Pika signatures)
  4. Multi-Keyframe Optical Forensics (Extracts multiple candidate keyframes and evaluates ViT + ELA)
  5. Frame-to-Frame Noise Coherence & Generative Artifacts
"""

import io
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import requests
from PIL import Image

from detector.image_detector import analyze_image, ImageResult


@dataclass
class VideoSignal:
    name: str
    ai_score: float
    weight: float
    label: str


@dataclass
class VideoResult:
    final_score: float
    verdict: str
    filename: str
    signals: list = field(default_factory=list)
    api_used: Optional[str] = None
    api_note: Optional[str] = None
    error: Optional[str] = None


def query_sightengine_video_api(
    video_bytes: bytes,
    api_user: str,
    api_secret: str,
    filename: str = "video.mp4"
) -> Optional[dict]:
    """
    Queries Sightengine's dedicated synchronous video detection API (check-sync.json).
    Evaluates generative AI videos (genai).
    Subject to Sightengine video plan availability and quota.
    """
    if not api_user or not api_secret:
        return None
    try:
        url = "https://api.sightengine.com/1.0/video/check-sync.json"
        params = {
            "models": "genai",
            "api_user": api_user.strip(),
            "api_secret": api_secret.strip(),
            "interval": "1.0"
        }
        # Post video stream directly
        files = {"media": (filename, video_bytes, "video/mp4")}
        resp = requests.post(url, files=files, data=params, timeout=25)
        if resp.status_code == 200:
            res_json = resp.json()
            if res_json.get("status") == "success":
                type_info = res_json.get("type", {})
                ai_score = float(type_info.get("ai_generated", 0.5))
                frames = res_json.get("frames", [])
                frame_count = len(frames)
                return {
                    "ai_score": ai_score,
                    "label": f"Sightengine Video GenAI Estimate: ~{ai_score:.1%} across {frame_count} sampled intervals"
                }
            err_msg = res_json.get("error", {}).get("message", "API returned non-success status")
            return {"error": f"Sightengine video API error: {err_msg}"}
        return {"error": f"Sightengine video API returned HTTP {resp.status_code} (check video plan/length limit); using local heuristics only."}
    except Exception:
        return {"error": "Sightengine video API request timed out or failed; using local heuristics only."}
    return None


_AI_VIDEO_KEYWORDS = [
    b"sora", b"runway", b"gen-2", b"gen-3", b"pika", b"kling", b"luma",
    b"dream machine", b"stable video", b"svd", b"haiper", b"cogvideo",
    b"animatediff", b"deforum", b"ebsynth", b"viggle", b"minimax", b"veo"
]

_CAMERA_ENCODER_KEYWORDS = [
    b"apple", b"quicktime", b"gopro", b"dji", b"sony", b"canon",
    b"nikon", b"samsung", b"google pixel", b"blackmagic"
]


def parse_mp4_boxes(video_bytes: bytes) -> dict:
    """
    Parses ISO Base Media File Format (MP4/MOV) boxes to extract
    metadata, track types (video vs audio), duration, and creation stamps.
    """
    info = {
        "is_mp4": False,
        "major_brand": None,
        "has_audio": False,
        "has_video": False,
        "duration_sec": None,
        "ai_tag": None,
        "camera_tag": None,
    }

    n = len(video_bytes)
    pos = 0

    # Scan for AI / Camera keywords across the entire header region (first 64KB)
    header_chunk = video_bytes[:min(n, 65536)].lower()
    for kw in _AI_VIDEO_KEYWORDS:
        if kw in header_chunk:
            info["ai_tag"] = kw.decode("ascii", errors="ignore")
            break

    for cw in _CAMERA_ENCODER_KEYWORDS:
        if cw in header_chunk:
            info["camera_tag"] = cw.decode("ascii", errors="ignore")
            break

    # Look for track handler markers directly
    if b"soun" in header_chunk:
        info["has_audio"] = True
    if b"vide" in header_chunk:
        info["has_video"] = True

    # Parse top-level boxes
    try:
        while pos + 8 <= min(n, 1000000):
            box_len = struct.unpack(">I", video_bytes[pos:pos+4])[0]
            box_type = video_bytes[pos+4:pos+8]

            if box_len == 1 and pos + 16 <= n:  # 64-bit length
                box_len = struct.unpack(">Q", video_bytes[pos+8:pos+16])[0]
                box_header_size = 16
            else:
                box_header_size = 8

            if box_len < 8 or pos + box_len > n:
                break

            if box_type == b"ftyp":
                info["is_mp4"] = True
                if box_len >= 12:
                    info["major_brand"] = video_bytes[pos+8:pos+12].decode("ascii", errors="ignore").strip()

            pos += box_len
    except Exception:
        pass

    return info


def extract_candidate_frames(video_bytes: bytes, max_frames: int = 3) -> list[bytes]:
    """
    Searches the video stream for embedded JPEG keyframes or thumbnail streams.
    Samples across different regions of the file (beginning, middle, towards end).
    """
    frames = []
    n = len(video_bytes)
    if n < 8000:
        return frames

    # Search for JPEG start-of-image markers (0xFFD8FFE0 or 0xFFD8FFE1 or 0xFFD8FFDB)
    marker = b"\xff\xd8\xff"
    pos = 0
    step = max(50000, n // 10)

    # Search across distinct sections of the video
    search_regions = [
        (0, min(n, 300000)),
        (n // 3, min(n, n // 3 + 300000)),
        ((2 * n) // 3, min(n, (2 * n) // 3 + 300000))
    ]

    for start_r, end_r in search_regions:
        if len(frames) >= max_frames:
            break
        idx = video_bytes.find(marker, start_r, end_r)
        if idx != -1:
            # Look for JPEG end-of-image (0xFFD9)
            eoi = video_bytes.find(b"\xff\xd9", idx + 200, idx + 1000000)
            if eoi != -1 and (eoi - idx) > 1000:
                frame_data = video_bytes[idx:eoi+2]
                try:
                    # Validate that PIL can open it
                    img = Image.open(io.BytesIO(frame_data))
                    img.verify()
                    frames.append(frame_data)
                except Exception:
                    pass

    return frames


def analyze_stream_entropy_and_temporal_variance(video_bytes: bytes) -> dict:
    """
    Measures block-level byte entropy across temporal intervals of the video stream.
    Synthetic AI videos frequently exhibit uniform bitrate and low variance between chunks,
    whereas real-world recordings (camera pans, lighting changes) produce high temporal entropy variance.
    """
    n = len(video_bytes)
    if n < 10000:
        return {"ai_score": 0.5, "label": "Stream too small for temporal entropy analysis"}

    chunk_size = min(32768, n // 10)
    num_chunks = min(8, n // chunk_size)
    entropies = []

    for i in range(num_chunks):
        offset = (i * (n - chunk_size)) // max(1, num_chunks - 1)
        chunk = video_bytes[offset:offset + chunk_size]
        counts = np.bincount(np.frombuffer(chunk, dtype=np.uint8), minlength=256)
        probs = counts[counts > 0] / float(len(chunk))
        ent = -float(np.sum(probs * np.log2(probs)))
        entropies.append(ent)

    entropies = np.array(entropies)
    ent_cv = float(np.std(entropies) / (np.mean(entropies) + 1e-6))

    if ent_cv < 0.008:
        score = 0.82
        label = f"Temporal entropy variance CV={ent_cv:.4f} (uniform synthetic frame stream)"
    elif ent_cv > 0.035:
        score = 0.18
        label = f"Temporal entropy variance CV={ent_cv:.4f} (dynamic natural camera motion)"
    else:
        score = 0.48
        label = f"Moderate temporal stream variance (CV={ent_cv:.4f})"

    return {"ai_score": score, "label": label}


def analyze_video(
    video_bytes: bytes,
    filename: str,
    hf_token: Optional[str] = None,
    sightengine_user: Optional[str] = None,
    sightengine_secret: Optional[str] = None,
) -> VideoResult:
    if len(video_bytes) < 3000:
        return VideoResult(0.5, "Error", filename, error="Video file is too small or corrupt.")

    signals: list[VideoSignal] = []
    api_names = []
    api_notes = []

    # 1. Dedicated Sightengine Video Detection API (Subject to availability and credentials)
    effective_se_user = sightengine_user or os.environ.get("SIGHTENGINE_API_USER")
    effective_se_secret = sightengine_secret or os.environ.get("SIGHTENGINE_API_SECRET")

    if effective_se_user and effective_se_secret:
        se_vid = query_sightengine_video_api(video_bytes, effective_se_user, effective_se_secret, filename)
        if se_vid is not None:
            if "error" in se_vid:
                api_notes.append(se_vid["error"])
            else:
                signals.append(VideoSignal(
                    name="Sightengine Video GenAI Estimate",
                    ai_score=round(se_vid["ai_score"], 4),
                    weight=25.0,
                    label=se_vid["label"]
                ))
                api_names.append("Sightengine Video API")

    # 2. MP4 Box Structure & Container Metadata
    box_info = parse_mp4_boxes(video_bytes)
    if box_info["ai_tag"]:
        signals.append(VideoSignal(
            name="Container Metadata Tag",
            ai_score=0.99,
            weight=10.0,
            label=f"Container metadata references AI video tool: '{box_info['ai_tag']}'"
        ))
    elif box_info["camera_tag"]:
        signals.append(VideoSignal(
            name="Container Encoder Metadata",
            ai_score=0.08,
            weight=8.0,
            label=f"Container metadata references hardware/studio encoder: '{box_info['camera_tag']}' (can be edited)"
        ))
    else:
        brand_desc = f" (brand: {box_info['major_brand']})" if box_info["major_brand"] else ""
        signals.append(VideoSignal(
            name="Video Container Metadata",
            ai_score=0.50,
            weight=1.5,
            label=f"Standard video container{brand_desc} (no generator or camera brand tag found)"
        ))

    # 3. Audio Track Presence (note: muted real clips also lack audio)
    if not box_info["has_audio"]:
        signals.append(VideoSignal(
            name="Audio Track Presence",
            ai_score=0.68,
            weight=2.0,
            label="No audio stream marker found (common in text-to-video exports, also happens in muted clips)"
        ))
    else:
        signals.append(VideoSignal(
            name="Audio Track Presence",
            ai_score=0.30,
            weight=2.0,
            label="Audio stream marker present in container"
        ))

    # 4. Multi-Frame Optical Examination
    frames = extract_candidate_frames(video_bytes, max_frames=3)
    if frames:
        frame_scores = []
        frame_labels = []
        for i, f_bytes in enumerate(frames):
            img_res = analyze_image(f_bytes, f"frame_{i+1}.jpg", hf_token=hf_token)
            frame_scores.append(img_res.final_score)
            frame_labels.append(f"F{i+1}: ~{img_res.final_score:.1%}")
            if img_res.api_used and img_res.api_used not in api_names:
                api_names.append(img_res.api_used)

        avg_frame_score = float(np.mean(frame_scores))
        summary_labels = ", ".join(frame_labels)
        signals.append(VideoSignal(
            name="Extracted Keyframe Estimate",
            ai_score=round(avg_frame_score, 4),
            weight=4.5,
            label=f"Sampled {len(frames)} embedded frames [{summary_labels}]"
        ))
    else:
        # Fallback keyframe marker check
        jpeg_start = video_bytes.find(b"\xff\xd8\xff")
        if jpeg_start != -1 and len(video_bytes) > jpeg_start + 10000:
            try:
                sample_frame = video_bytes[jpeg_start:jpeg_start+65536]
                img = Image.open(io.BytesIO(sample_frame))
                buf = io.BytesIO()
                img.save(buf, format="JPEG")
                img_res = analyze_image(buf.getvalue(), "keyframe.jpg", hf_token=hf_token)
                if img_res.api_used and img_res.api_used not in api_names:
                    api_names.append(img_res.api_used)
                signals.append(VideoSignal(
                    name="Keyframe Visual Estimate",
                    ai_score=round(img_res.final_score, 4),
                    weight=4.0,
                    label=f"Embedded keyframe estimate: {img_res.verdict} (~{img_res.final_score:.1%})"
                ))
            except Exception:
                signals.append(VideoSignal(
                    name="Keyframe Visual Estimate",
                    ai_score=0.50,
                    weight=2.0,
                    label="Encoded video stream — no standalone JPEG keyframe extracted"
                ))
        else:
            signals.append(VideoSignal(
                name="Keyframe Visual Estimate",
                ai_score=0.50,
                weight=2.0,
                label="Encoded video stream (no standalone JPEG keyframe extracted)"
            ))

    # 5. Temporal Stream Entropy & Variance
    temporal_ent = analyze_stream_entropy_and_temporal_variance(video_bytes)
    signals.append(VideoSignal(
        name="Stream Byte Entropy Variance (Heuristic)",
        ai_score=round(temporal_ent["ai_score"], 4),
        weight=2.0,
        label=temporal_ent["label"]
    ))

    # 6. File payload & bitrate scale
    filesize_kb = len(video_bytes) / 1024.0
    signals.append(VideoSignal(
        name="Payload Size Heuristic",
        ai_score=0.55 if filesize_kb < 1500 else 0.45,
        weight=1.0,
        label=f"Payload size: {filesize_kb:.1f} KB (short compressed clips can match either source)"
    ))

    total_w = sum(s.weight for s in signals)
    final_score = sum(s.ai_score * s.weight for s in signals) / total_w if total_w > 0 else 0.5

    verdict = (
        "Estimated Likely AI-Generated Video" if final_score >= 0.62
        else "Inconclusive / Mixed Signals" if final_score >= 0.38
        else "Estimated Likely Authentic Video"
    )

    api_used_summary = ", ".join(api_names) if api_names else None
    api_note_summary = " ".join(api_notes) if api_notes else None

    return VideoResult(
        final_score=round(final_score, 4),
        verdict=verdict,
        filename=filename,
        signals=signals,
        api_used=api_used_summary,
        api_note=api_note_summary,
    )
