# Whisper OpenAI API → Bazarr ASR Adapter

ARM64-ready HTTP adapter for the Bazarr ASR API. It does **not** load Whisper or any ML model. Audio is forwarded to an existing OpenAI-compatible Whisper API.

## DGX Spark / deployment

Works on `linux/arm64` (DGX Spark). The image is a normal Python image with no CUDA, model weights, or GPU runtime dependency.

```bash
docker build --platform linux/arm64 -t whisper-bazarr-adapter .
docker run --rm -p 8000:8000 \
  -e API_BASE_URL=http://192.168.4.111:8002/v1 \
  -e MODEL=whisper-1 \
  whisper-bazarr-adapter
```

Copy `.env.example` to `.env` and adjust values. The container listens on port 8000.

## Endpoints

- `GET /status` returns the version and status fields expected by Bazarr's provider connection test.
- `GET /health` checks whether the upstream OpenAI-compatible API is reachable and reports model availability.
- Logs use clear lifecycle markers: `[BAZARR]`, `[UPLOAD]`, `[SPRACHERKENNUNG]`, `[TRANSKRIPTION]`, and `[UPSTREAM]`, including filename, upload size, HTTP status, and elapsed time.
- `GET /status`
- `POST /asr` multipart: `audio_file`, optional `task` (transcribe/translate), `language`, `output` (srt/vtt/txt/text)
- `POST /transcribe` multipart: `audio_file`, optional `language`
- `POST /detect-language` multipart: `audio_file`

The adapter asks the upstream API for the requested response format. If the upstream API does not support a requested subtitle format, use `txt` or `text`.

## Configuration

See `.env.example`. `API_KEY` is optional for servers that do not require authentication. Never commit real credentials.

## Notes

- Designed as a protocol adapter, not an inference server.
- Audio size is limited by `MAX_UPLOAD_MB`.
- Health status is available at `/status`.
