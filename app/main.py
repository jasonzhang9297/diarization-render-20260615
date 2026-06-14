from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from openai import OpenAI


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
DEFAULT_MODEL = "gpt-4o-transcribe-diarize"

app = FastAPI(title="Diarization", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY is not configured on the server.",
        )


def result_to_dict(result: Any) -> dict[str, Any]:
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if isinstance(result, dict):
        return result
    text = getattr(result, "text", None)
    return {"text": text if isinstance(text, str) else str(result)}


def segment_speaker(segment: dict[str, Any]) -> str:
    speaker = segment.get("speaker") or segment.get("speaker_id")
    if speaker is None:
        speaker = segment.get("speaker_label")
    return str(speaker or "Speaker")


def segment_text(segment: dict[str, Any]) -> str:
    text = segment.get("text")
    if isinstance(text, str):
        return text.strip()
    return ""


def plain_text_from_result(payload: dict[str, Any]) -> str:
    segments = payload.get("segments")
    if not isinstance(segments, list):
        return str(payload.get("text") or "").strip()

    lines: list[str] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        text = segment_text(segment)
        if not text:
            continue
        start = segment.get("start")
        end = segment.get("end")
        time_bits = []
        if isinstance(start, (int, float)):
            time_bits.append(f"{start:.2f}")
        if isinstance(end, (int, float)):
            time_bits.append(f"{end:.2f}")
        timing = f"[{' - '.join(time_bits)}] " if time_bits else ""
        lines.append(f"{timing}{segment_speaker(segment)}: {text}")
    return "\n".join(lines).strip()


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return Path("app/static/index.html").read_text(encoding="utf-8")


@app.post("/api/diarize")
async def diarize(
    audio: UploadFile = File(...),
    language: str = Form(""),
) -> JSONResponse:
    require_api_key()

    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Please upload an audio file.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Audio file is larger than the 25 MB API upload limit.",
        )

    suffix = Path(audio.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)

    try:
        client = OpenAI()
        request: dict[str, Any] = {
            "model": DEFAULT_MODEL,
            "response_format": "diarized_json",
            "chunking_strategy": "auto",
        }
        if language.strip():
            request["language"] = language.strip()

        with tmp_path.open("rb") as audio_file:
            result = client.audio.transcriptions.create(file=audio_file, **request)
        payload = result_to_dict(result)
        transcript = plain_text_from_result(payload)
        return JSONResponse(
            {
                "filename": audio.filename,
                "model": DEFAULT_MODEL,
                "transcript": transcript,
                "raw": payload,
            }
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/example")
def example() -> JSONResponse:
    sample = {
        "segments": [
            {"start": 0.0, "end": 2.4, "speaker": "Speaker 1", "text": "Welcome."},
            {"start": 2.5, "end": 5.0, "speaker": "Speaker 2", "text": "Thanks."},
        ]
    }
    return JSONResponse({"transcript": plain_text_from_result(sample), "raw": sample})

