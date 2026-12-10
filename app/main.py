import logging
import os
from io import BytesIO
from typing import Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, Response

BASE_URL = os.getenv("API_BASE_URL", "http://192.168.4.111:8002/v1").rstrip("/")
API_KEY = os.getenv("API_KEY", "")
MODEL = os.getenv("MODEL", "whisper-1")
TIMEOUT = float(os.getenv("TIMEOUT", "300"))
MAX_UPLOAD = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("bazarr-adapter")
app = FastAPI(title="Whisper API to Bazarr Adapter", version="1.0.0")


def headers():
    return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}


@app.get("/status")
async def status():
    return {"status": "ok", "adapter": "whisper-bazarr", "model": MODEL, "upstream": BASE_URL}


async def transcribe(file: UploadFile, task: str, language: str | None, output: str):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty audio upload")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Audio upload exceeds MAX_UPLOAD_MB")
    if task not in ("transcribe", "translate"):
        raise HTTPException(400, "task must be transcribe or translate")
    if output not in ("json", "text", "txt", "srt", "vtt"):
        raise HTTPException(400, "Unsupported output format")
    files = {"file": (file.filename or "audio.wav", BytesIO(data), file.content_type or "application/octet-stream")}
    form = {"model": MODEL, "response_format": "text" if output in ("text", "txt") else output}
    if language:
        form["language"] = language
    endpoint = "translations" if task == "translate" else "transcriptions"
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            r = await client.post(f"{BASE_URL}/audio/{endpoint}", headers=headers(), data=form, files=files)
            r.raise_for_status()
    except httpx.HTTPStatusError as e:
        detail = e.response.text[:2000]
        log.error("Upstream returned %s: %s", e.response.status_code, detail)
        raise HTTPException(502, f"Whisper API error ({e.response.status_code}): {detail}")
    except httpx.HTTPError as e:
        log.exception("Whisper API connection failed")
        raise HTTPException(502, f"Whisper API connection failed: {e}")
    return r.text, r.headers.get("content-type", "text/plain")


@app.post("/asr")
async def asr(
    audio_file: UploadFile = File(...),
    task: Literal["transcribe", "translate"] = Form("transcribe"),
    language: str | None = Form(None),
    output: str = Form("srt"),
    encode: bool = Form(False),
):
    text, content_type = await transcribe(audio_file, task, language, output)
    if output == "json":
        from fastapi.responses import JSONResponse
        import json
        try:
            return JSONResponse(content=json.loads(text))
        except ValueError:
            return PlainTextResponse(text)
    return Response(content=text.encode(), media_type=content_type)


@app.post("/transcribe")
async def transcribe_endpoint(audio_file: UploadFile = File(...), language: str | None = Form(None)):
    text, _ = await transcribe(audio_file, "transcribe", language, "text")
    return {"text": text}


@app.post("/detect-language")
async def detect_language(audio_file: UploadFile = File(...)):
    data = await audio_file.read()
    if not data or len(data) > MAX_UPLOAD:
        raise HTTPException(400, "Invalid or oversized audio upload")
    files = {"file": (audio_file.filename or "audio.wav", BytesIO(data), audio_file.content_type or "application/octet-stream")}
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            r = await client.post(f"{BASE_URL}/audio/transcriptions", headers=headers(), data={"model": MODEL, "response_format": "verbose_json"}, files=files)
            r.raise_for_status()
        payload = r.json()
        return {"language": payload.get("language"), "text": payload.get("text", "")}
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Whisper API request failed: {e}")
