# Whisper-OpenAI-API → Bazarr-ASR-Adapter

Ein HTTP-Adapter für die ASR-Schnittstelle von Bazarr. Er lädt **kein Whisper-Modell** und führt keine lokale Inferenz aus. Audiodateien werden an eine bereits konfigurierte, OpenAI-kompatible Whisper-API weitergeleitet.

Der Adapter ist für `linux/arm64` ausgelegt, beispielsweise für einen DGX Spark. Das Image benötigt keine CUDA-, GPU- oder Modelldateien.

## Voraussetzungen

- Docker mit Build-Unterstützung für `linux/arm64`
- Eine erreichbare OpenAI-kompatible Whisper-API mit den Endpunkten `/audio/transcriptions` und `/models`
- Optional `ffmpeg` im Adapter-Container für den Spracherkennungs-Ausschnitt; das Standard-Image enthält `ffmpeg` nicht
- Bazarr mit einem benutzerdefinierten ASR-Provider auf Basis dieser HTTP-API

Für Übersetzungen muss das Backend zusätzlich `/audio/translations` bereitstellen. Andernfalls antwortet der Adapter mit HTTP 501, ohne eine normale Transkription als Übersetzung auszugeben.

## Konfiguration

Die Beispielkonfiguration liegt in [`.env.example`](.env.example). Für eine lokale Konfiguration die Datei kopieren und die Werte anpassen:

```bash
cp .env.example .env
```

Die Datei `.env` wird von Git ignoriert. Reale Zugangsdaten dürfen nicht committet werden.

| Variable | Standard in `compose.yaml` | Beschreibung |
| --- | --- | --- |
| `API_BASE_URL` | `http://192.168.4.111:8002/v1` | Basis-URL der Upstream-API ohne Endpunktpfad |
| `API_KEY` | leer | Optional; wird als Bearer-Token an das Backend gesendet |
| `MODEL` | `whisper-1` | Beim Upstream zu verwendendes Modell |
| `TIMEOUT` | `300` | Zeitlimit für Upstream-Anfragen in Sekunden |
| `LOG_LEVEL` | `INFO` | Log-Level des Adapters, beispielsweise `INFO`, `WARNING` oder `ERROR` |
| `MAX_UPLOAD_MB` | `200` | Maximale Größe des hochgeladenen Audios in MiB |

Zusätzlich unterstützt `app/main.py` folgende Umgebungsvariablen. Sie werden in `compose.yaml` nicht vorbelegt:

| Variable | Standard | Beschreibung |
| --- | --- | --- |
| `MAX_CONCURRENCY` | `1` | Maximal gleichzeitige Upstream-Verarbeitungen |
| `DETECT_SECONDS` | `30` | Standardlänge des Spracherkennungs-Ausschnitts in Sekunden |
| `FFMPEG_BIN` | `ffmpeg` | Name oder Pfad des FFmpeg-Programms |
| `PCM_SAMPLE_RATE` | `16000` | Abtastrate für rohes PCM und erzeugte WAV-Dateien |
| `PCM_CHANNELS` | `1` | Kanalzahl für rohes PCM |
| `PCM_BITS_PER_SAMPLE` | `16` | Bittiefe für rohes PCM |
| `ADAPTER_VERSION` | `2.1.0` | Versionsangabe in API-Antworten |

Beachte: `compose.yaml` setzt für `TIMEOUT` und `MAX_UPLOAD_MB` andere Standardwerte als der direkte Python-Start. Die Compose-Standardwerte haben daher Vorrang, sofern die Variablen nicht explizit gesetzt werden.

## Docker auf ARM64 starten

Image bauen und Container mit den Compose-Umgebungswerten starten:

```bash
docker build --platform linux/arm64 -t whisper-bazarr-adapter .
docker compose up --build -d
```

Alternativ ohne Compose:

```bash
docker build --platform linux/arm64 -t whisper-bazarr-adapter .
docker run --rm -p 8000:8000 \
  --env-file .env \
  -e API_BASE_URL=http://192.168.4.111:8002/v1 \
  -e MODEL=whisper-1 \
  -e TIMEOUT=300 \
  -e MAX_UPLOAD_MB=200 \
  whisper-bazarr-adapter
```

Der Adapter lauscht im Container auf Port `8000`. Die Compose-Konfiguration veröffentlicht ihn ebenfalls unter `localhost:8000`.

## Bazarr einrichten

1. In Bazarr einen ASR-/Transkriptionsprovider mit benutzerdefinierter API erstellen.
2. Als Adapter-URL `http://<adapter-host>:8000` eintragen, sofern Bazarr den Pfad selbst ergänzt. Bei vollständiger Endpunktkonfiguration ist `http://<adapter-host>:8000/asr` zu verwenden.
3. Audio als `audio_file` im Multipart-Formular senden. Die Parameter `task`, `language`, `output` und `encode` können als Query-Parameter oder Formfelder übergeben werden.
4. Die Provider-Verbindung mit `GET /status` testen. Für eine ausführliche Backend-Prüfung `GET /health` aufrufen.

## HTTP-Endpunkte

### `POST /asr`

Transkribiert oder übersetzt eine Audiodatei. Das Datei-Feld heißt `audio_file`.

| Parameter | Standard | Werte und Bedeutung |
| --- | --- | --- |
| `task` | `transcribe` | `transcribe` oder `translate` |
| `language` | automatisch | Sprachcode, beispielsweise `de` oder `en`; komplette englische Sprachnamen werden ebenfalls akzeptiert |
| `output` | `srt` | `srt`, `vtt`, `txt`, `text` oder `json` |
| `encode` | `true` | `true`: Originaldatei unverändert weiterleiten. `false`: Bazarrs rohes PCM in WAV verpacken. |

Der Adapter ruft beim Upstream `/audio/transcriptions` für `transcribe` beziehungsweise `/audio/translations` für `translate` auf.

### `POST /transcribe`

Einfacher Transkriptions-Endpunkt mit dem Antwortfeld `text`. Das Upload-Feld kann `audio_file` oder `file` heißen; `language` ist optional. Die Originaldatei wird unverändert weitergeleitet.

### `POST /detect-language`

Erkennt die Sprache anhand eines Audio-Ausschnitts und sendet `verbose_json` an `/audio/transcriptions`.

Upload-Feld: `audio_file`.

| Parameter | Standard | Bedeutung |
| --- | --- | --- |
| `encode` | `true` | Wie bei `/asr`; `false` schneidet rohes PCM direkt |
| `detect_lang_length` | `DETECT_SECONDS` beziehungsweise `30` | Länge des Ausschnitts in Sekunden |
| `detect_lang_offset` | `0` | Startoffset in Sekunden |

Die Antwort enthält `detected_language`, `language_code` und `confidence`. Ohne `ffmpeg` oder bei einem fehlgeschlagenen Schnitt wird die komplette Datei an das Backend gesendet.

### `GET /status`

Liefert `version` und `status: "ok"`. Dieser Endpunkt prüft keine Upstream-Verbindung und eignet sich für den Basis-Test des Containers und die Bazarr-Provider-Erkennung.

### `GET /health`

Ruft beim Upstream `/models` auf. Die Antwort enthält Backend- und Modellstatus sowie die verfügbare Modellliste.

- HTTP 200: Backend erreichbar; das konfigurierte Modell ist vorhanden oder die Modellliste ist leer.
- HTTP 503 mit `status: "degraded"`: Das konfigurierte Modell fehlt in einer nicht leeren Modellliste.
- HTTP 503: Backend nicht erreichbar oder Antwort nicht lesbar.

## Ausgabeformate

- `srt`: Untertitel mit Komma als Dezimaltrennzeichen
- `vtt`: WebVTT-Untertitel mit Punkt als Dezimaltrennzeichen
- `txt` und `text`: reiner Text mit `Content-Type: text/plain`
- `json`: unveränderte JSON-Antwort des Upstreams

Wenn ein Backend `srt` oder `vtt` ablehnt, versucht der Adapter erneut mit `response_format=verbose_json` und erzeugt die Untertitel selbst aus den Segmenten.

## Rohes PCM

Bei `encode=false` erwartet `/asr` beziehungsweise `/detect-language` rohe, headerlose PCM-Daten. Der Adapter verpackt sie mit den konfigurierten Werten `PCM_SAMPLE_RATE`, `PCM_CHANNELS` und `PCM_BITS_PER_SAMPLE` in eine WAV-Datei. Bei der Spracherkennung wird zuerst der gewünschte Ausschnitt genommen; ist dieser leer, verwendet der Adapter den Dateianfang.

## Fehler und Limits

- Leere Uploads: HTTP 400
- Upload über `MAX_UPLOAD_MB`: HTTP 413
- Ungültige `task`- oder `output`-Werte: HTTP 400
- Upstream-Verbindungsfehler und andere Upstream-Fehler: HTTP 502
- Nicht verfügbare Übersetzungsfunktion (`404` oder `405` von `/audio/translations`): HTTP 501

Die HTTP-501-Meldung wird als Information mit Dateiname, Verarbeitungszeit und Fehlertext protokolliert. Es gibt keinen Traceback und keine automatische Rückgabe einer normalen Transkription. Alle anderen Ausnahmen werden weiterhin mit `ERROR` und Traceback protokolliert.

Bei `MAX_CONCURRENCY=1` werden Upstream-Anfragen nacheinander verarbeitet. Wartende Anfragen zählen nicht gegen das Upstream-Timeout.
