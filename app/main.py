"""Bazarr ASR adapter -> OpenAI-compatible Whisper API (z.B. whisper.cpp).

Bildet das Verhalten des alten whisperx-blackwell-bazarr nach:
- task/language/output/encode kommen als Query-Parameter (Form wird zusätzlich akzeptiert)
- encode=false: rohes PCM (16 kHz, mono, s16le) wird in WAV verpackt
- /detect-language: nur ein Ausschnitt (Standard 30 s), Antwort mit language_code
"""
from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
import wave

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response

BASE_URL = os.getenv("API_BASE_URL", "http://192.168.4.111:8002/v1").rstrip("/")
API_KEY = os.getenv("API_KEY", "")
MODEL = os.getenv("MODEL", "whisper-1")
TIMEOUT = float(os.getenv("TIMEOUT", "3600"))
MAX_UPLOAD = int(os.getenv("MAX_UPLOAD_MB", "2048")) * 1024 * 1024
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "1"))
DETECT_SECONDS = int(os.getenv("DETECT_SECONDS", "30"))
FFMPEG = os.getenv("FFMPEG_BIN", "ffmpeg")
PCM_RATE = int(os.getenv("PCM_SAMPLE_RATE", "16000"))
PCM_CHANNELS = int(os.getenv("PCM_CHANNELS", "1"))
PCM_WIDTH = int(os.getenv("PCM_BITS_PER_SAMPLE", "16")) // 8
VERSION = os.getenv("ADAPTER_VERSION", "2.1.0")

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger("bazarr-adapter")


class _NoStatusLog(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not any(path in record.getMessage() for path in ("/status", "/health"))


logging.getLogger("uvicorn.access").addFilter(_NoStatusLog())

app = FastAPI(title="Whisper API to Bazarr Adapter", version=VERSION)
_sem = asyncio.Semaphore(MAX_CONCURRENCY)  # whisper.cpp arbeitet seriell -> hier anstehen, nicht im Timeout

OUTPUT_FORMATS = {"srt", "vtt", "txt", "text", "json"}
MEDIA = {"srt": "text/plain", "vtt": "text/vtt", "txt": "text/plain", "text": "text/plain"}

LANG_CODE_TO_NAME = {
    "en": "english", "de": "german", "fr": "french", "es": "spanish", "it": "italian", "pt": "portuguese",
    "nl": "dutch", "pl": "polish", "ru": "russian", "uk": "ukrainian", "tr": "turkish", "ar": "arabic",
    "he": "hebrew", "fa": "persian", "hi": "hindi", "ja": "japanese", "ko": "korean", "zh": "chinese",
    "sv": "swedish", "da": "danish", "no": "norwegian", "fi": "finnish", "cs": "czech", "sk": "slovak",
    "hu": "hungarian", "ro": "romanian", "bg": "bulgarian", "el": "greek", "hr": "croatian", "sr": "serbian",
    "sl": "slovenian", "lt": "lithuanian", "lv": "latvian", "et": "estonian", "id": "indonesian",
    "ms": "malay", "th": "thai", "vi": "vietnamese", "ca": "catalan", "eu": "basque", "gl": "galician",
    "cy": "welsh", "is": "icelandic", "sq": "albanian", "mk": "macedonian", "bs": "bosnian",
}
LANG_NAME_TO_CODE = {v: k for k, v in LANG_CODE_TO_NAME.items()}


# --- Helfer ---------------------------------------------------------------

def _headers() -> dict:
    return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}


def _pick(*values, default=None):
    for v in values:
        if v is not None and v != "":
            return v
    return default


def _to_bool(value, default: bool) -> bool:
    if value is None or value == "":
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _norm_language(lang: str | None) -> str | None:
    if not lang:
        return None
    lang = lang.strip().lower()
    if lang in ("auto", "und", "none"):
        return None
    return LANG_NAME_TO_CODE.get(lang, lang)


def _pcm_to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(PCM_CHANNELS)
        w.setsampwidth(PCM_WIDTH)
        w.setframerate(PCM_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def _ffmpeg_cut(raw: bytes, filename: str | None, offset: int, length: int) -> bytes | None:
    """Schneidet mit ffmpeg einen Ausschnitt als WAV. None, wenn ffmpeg fehlt oder scheitert."""
    if shutil.which(FFMPEG) is None:
        return None
    ext = os.path.splitext(filename or "")[1] or ".bin"
    tmpdir = tempfile.mkdtemp(prefix="wba_")
    path = os.path.join(tmpdir, "in" + ext)
    try:
        with open(path, "wb") as f:
            f.write(raw)
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if offset:
            cmd += ["-ss", str(offset)]
        cmd += ["-t", str(length), "-i", path, "-f", "wav", "-acodec", "pcm_s16le",
                "-ar", str(PCM_RATE), "-ac", str(PCM_CHANNELS), "pipe:1"]
        proc = subprocess.run(cmd, capture_output=True, timeout=300)
        if proc.returncode != 0 or not proc.stdout:
            log.warning("ffmpeg cut failed: %s", (proc.stderr or b"").decode("utf-8", "replace")[-300:])
            return None
        return proc.stdout
    except Exception as exc:  # noqa: BLE001
        log.warning("ffmpeg cut error: %s", exc)
        return None
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty audio upload")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Audio upload exceeds MAX_UPLOAD_MB")
    return data


def _prepare(data: bytes, filename: str | None, content_type: str | None, encode: bool):
    """encode=false: Bazarr schickt rohes PCM -> in WAV verpacken. encode=true: Datei unverändert weiterreichen."""
    if not encode:
        return "audio.wav", _pcm_to_wav(data), "audio/wav"
    return filename or "audio.bin", data, content_type or "application/octet-stream"


async def _upstream(endpoint: str, audio: tuple, fields: dict) -> httpx.Response:
    name, content, ctype = audio
    files = {"file": (name, io.BytesIO(content), ctype)}
    form = {"model": MODEL, **fields}
    timeout = httpx.Timeout(TIMEOUT, connect=10.0)
    started = time.perf_counter()
    log.info("[UPSTREAM] Anfrage gesendet | endpoint=/audio/%s | modell=%s | datei=%s", endpoint, MODEL, name)
    try:
        async with _sem:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(f"{BASE_URL}/audio/{endpoint}", headers=_headers(), data=form, files=files)
        log.info("[UPSTREAM] Antwort erhalten | endpoint=/audio/%s | http=%s | dauer=%.2fs", endpoint, response.status_code, time.perf_counter() - started)
        return response
    except httpx.HTTPError as exc:
        log.error("Whisper API connection failed: %r", exc)
        raise HTTPException(502, f"Whisper API connection failed: {exc!r}")


def _fail(r: httpx.Response):
    detail = r.text[:2000]
    log.error("Upstream returned %s: %s", r.status_code, detail)
    raise HTTPException(502, f"Whisper API error ({r.status_code}): {detail}")


def _ts(seconds: float, vtt: bool) -> str:
    frac, whole = math.modf(max(seconds, 0.0))
    ms = int(round(frac * 1000))
    if ms == 1000:
        ms, whole = 0, whole + 1
    h, rem = divmod(int(whole), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}{'.' if vtt else ','}{ms:03d}"


def _render_segments(payload: dict, fmt: str) -> str:
    segs = payload.get("segments") or []
    if fmt in ("text", "txt"):
        return "\n".join(str(s.get("text", "")).strip() for s in segs) or str(payload.get("text", ""))
    vtt = fmt == "vtt"
    out = ["WEBVTT\n"] if vtt else []
    for i, s in enumerate(segs, 1):
        out.append(f"{i}\n{_ts(float(s.get('start', 0)), vtt)} --> {_ts(float(s.get('end', 0)), vtt)}\n"
                   f"{str(s.get('text', '')).strip()}\n")
    return "\n".join(out)


async def _run_asr(audio: tuple, task: str, language: str | None, output: str) -> Response:
    fmt = "text" if output in ("text", "txt") else output
    fields: dict = {"response_format": fmt}
    if language:
        fields["language"] = language

    endpoint = "translations" if task == "translate" else "transcriptions"
    marker = "[ÜBERSETZUNG]" if task == "translate" else "[TRANSKRIPTION]"
    r = await _upstream(endpoint, audio, fields)

    # Niemals eine normale Transkription als Übersetzung ausgeben.
    if task == "translate" and r.status_code in (404, 405):
        log.info("%s Vom Backend nicht unterstützt | endpoint=/audio/translations | http=%s",
                 marker, r.status_code)
        raise HTTPException(
            501,
            "Übersetzung wird vom konfigurierten Whisper-Backend nicht unterstützt. "
            "Der Endpunkt /audio/translations ist nicht verfügbar. "
            "Es wurde bewusst keine normale Transkription als Übersetzung zurückgegeben."
        )

    # Server kennt srt/vtt nicht -> aus verbose_json desselben Endpunkts selbst bauen.
    if r.status_code in (400, 415, 422) and fmt in ("srt", "vtt"):
        log.warning("%s Upstream lehnt %s ab, versuche verbose_json", marker, fmt)
        r2 = await _upstream(endpoint, audio, {**fields, "response_format": "verbose_json"})
        if r2.status_code == 200:
            return Response(_render_segments(r2.json(), fmt).encode("utf-8"), media_type=MEDIA[fmt])
        if task == "translate" and r2.status_code in (404, 405):
            log.info("%s Übersetzung vom Backend nicht unterstützt | endpoint=/audio/translations | http=%s",
                     marker, r2.status_code)
            raise HTTPException(501, "Übersetzung wird vom konfigurierten Whisper-Backend nicht unterstützt.")
        _fail(r2)

    if r.status_code != 200:
        _fail(r)

    if fmt == "json":
        return JSONResponse(content=r.json())
    return Response(content=r.content, media_type=MEDIA.get(fmt, "text/plain"))


# --- Endpunkte ------------------------------------------------------------

@app.get("/status")
async def status():
    # Bazarr reads the version field from this endpoint during its provider test.
    return {"version": VERSION, "status": "ok"}


@app.get("/health")
async def health():
    """Deep health check: verify upstream connectivity and configured model availability."""
    started = time.perf_counter()
    try:
        timeout = httpx.Timeout(8.0, connect=3.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{BASE_URL}/models", headers=_headers())
        response.raise_for_status()
        payload = response.json()
        models = [str(item.get("id", "")) for item in payload.get("data", []) if isinstance(item, dict)]
        model_available = MODEL in models if models else None
        elapsed = time.perf_counter() - started
        log.info("[HEALTH] Backend erreichbar | model=%s | model_available=%s | dauer=%.2fs", MODEL, model_available, elapsed)
        result = {"status": "ok" if model_available is not False else "degraded", "adapter_version": VERSION, "upstream": "reachable", "configured_model": MODEL, "model_available": model_available, "available_models": models, "duration_seconds": round(elapsed, 3)}
        return JSONResponse(status_code=200 if model_available is not False else 503, content=result)
    except (httpx.HTTPError, ValueError) as exc:
        elapsed = time.perf_counter() - started
        log.error("[HEALTH] Backend nicht erreichbar | url=%s/models | dauer=%.2fs | fehler=%s", BASE_URL, elapsed, exc)
        raise HTTPException(503, f"Whisper backend unavailable: {exc}")


@app.post("/asr")
async def asr(
    audio_file: UploadFile = File(...),
    task_q: str | None = Query(None, alias="task"),
    language_q: str | None = Query(None, alias="language"),
    output_q: str | None = Query(None, alias="output"),
    encode_q: str | None = Query(None, alias="encode"),
    task_f: str | None = Form(None, alias="task"),
    language_f: str | None = Form(None, alias="language"),
    output_f: str | None = Form(None, alias="output"),
    encode_f: str | None = Form(None, alias="encode"),
):
    task = str(_pick(task_q, task_f, default="transcribe")).lower()
    output = str(_pick(output_q, output_f, default="srt")).lower()
    language = _norm_language(_pick(language_q, language_f))
    encode = _to_bool(_pick(encode_q, encode_f), True)

    if task not in ("transcribe", "translate"):
        raise HTTPException(400, "task must be transcribe or translate")
    if output not in OUTPUT_FORMATS:
        raise HTTPException(400, f"Unsupported output '{output}'")

    started = time.perf_counter()
    filename = audio_file.filename or "unbekannt"
    log.info("[BAZARR] Anfrage empfangen | route=/asr | datei=%s | task=%s | sprache=%s | format=%s", filename, task, language or "auto", output)
    data = await _read_upload(audio_file)
    log.info("[UPLOAD] Datei empfangen | datei=%s | groesse=%.2f MB", filename, len(data) / (1024 * 1024))
    audio = _prepare(data, audio_file.filename, audio_file.content_type, encode)
    marker = "[ÜBERSETZUNG]" if task == "translate" else "[TRANSKRIPTION]"
    log.info("%s Gestartet | datei=%s | modell=%s | task=%s", marker, filename, MODEL, task)
    try:
        result = await _run_asr(audio, task, language, output)
        log.info("%s Abgeschlossen | datei=%s | dauer=%.2fs | ausgabe=%d bytes",
                 marker, filename, time.perf_counter() - started, len(result.body))
        return result
    except HTTPException as exc:
        if exc.status_code == 501:
            log.info("%s Fehlgeschlagen | datei=%s | dauer=%.2fs | http=501 | fehler=%s",
                     marker, filename, time.perf_counter() - started, exc.detail)
        else:
            log.exception("%s Fehlgeschlagen | datei=%s | dauer=%.2fs | fehler=%s",
                          marker, filename, time.perf_counter() - started, exc)
        raise
    except Exception as exc:
        log.exception("%s Fehlgeschlagen | datei=%s | dauer=%.2fs | fehler=%s",
                      marker, filename, time.perf_counter() - started, exc)
        raise


@app.post("/detect-language")
async def detect_language(
    audio_file: UploadFile = File(...),
    encode_q: str | None = Query(None, alias="encode"),
    encode_f: str | None = Form(None, alias="encode"),
    length_q: int | None = Query(None, alias="detect_lang_length"),
    offset_q: int | None = Query(None, alias="detect_lang_offset"),
    length_f: int | None = Form(None, alias="detect_lang_length"),
    offset_f: int | None = Form(None, alias="detect_lang_offset"),
):
    encode = _to_bool(_pick(encode_q, encode_f), True)
    length = int(_pick(length_q, length_f, default=DETECT_SECONDS))
    offset = int(_pick(offset_q, offset_f, default=0))
    started = time.perf_counter()
    filename = audio_file.filename or "unbekannt"
    log.info("[BAZARR] Anfrage empfangen | route=/detect-language | datei=%s", filename)
    data = await _read_upload(audio_file)
    log.info("[UPLOAD] Datei empfangen | datei=%s | groesse=%.2f MB", filename, len(data) / (1024 * 1024))
    log.info("[SPRACHERKENNUNG] Gestartet | datei=%s | ausschnitt=%ss ab %ss", filename, length, offset)
    if not encode:
        bps = PCM_RATE * PCM_CHANNELS * PCM_WIDTH
        frame = PCM_CHANNELS * PCM_WIDTH
        start = (offset * bps) // frame * frame
        chunk = data[start:start + length * bps] or data[:length * bps]
        audio = ("audio.wav", _pcm_to_wav(chunk), "audio/wav")
    else:
        cut = await asyncio.to_thread(_ffmpeg_cut, data, audio_file.filename, offset, length)
        if cut is not None:
            audio = ("audio.wav", cut, "audio/wav")
        else:
            log.warning("Kein ffmpeg-Ausschnitt möglich, sende komplette Datei (langsam)")
            audio = _prepare(data, audio_file.filename, audio_file.content_type, True)

    r = await _upstream("transcriptions", audio, {"response_format": "verbose_json"})
    if r.status_code != 200:
        _fail(r)
    raw_lang = str(r.json().get("language") or "").strip().lower()
    if not raw_lang:
        raise HTTPException(502, "Upstream returned no language (verbose_json unsupported?)")
    code = LANG_NAME_TO_CODE.get(raw_lang, raw_lang)
    log.info("[SPRACHERKENNUNG] Abgeschlossen | datei=%s | sprache=%s | dauer=%.2fs", filename, code, time.perf_counter() - started)
    return {
        "detected_language": LANG_CODE_TO_NAME.get(code, raw_lang),
        "language_code": code,
        "confidence": 1.0,
    }


@app.post("/transcribe")
async def transcribe_endpoint(
    audio_file: UploadFile | None = File(None),
    file: UploadFile | None = File(None),
    language: str | None = Form(None),
):
    upload = audio_file or file
    if upload is None:
        raise HTTPException(422, "audio_file (or file) is required")
    data = await _read_upload(upload)
    audio = _prepare(data, upload.filename, upload.content_type, True)
    resp = await _run_asr(audio, "transcribe", _norm_language(language), "text")
    return {"text": resp.body.decode("utf-8").strip()}
