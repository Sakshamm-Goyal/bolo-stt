# Bolo: real-time multilingual speech to text (audio or video)

Speak in any language, or switch between languages mid-sentence (Hindi + English, Tamil, Spanish, Japanese…). The words show up on screen as you talk. You can also turn on the camera: the video is recorded with live subtitles and later plays back with synced captions. Every recording is saved to PostgreSQL. The history dashboard supports create, read, update, delete and search, and can read any transcript aloud using open-source voices.

**Live demo:** https://bolo-stt.onrender.com (free tier: the first visit after idle can take ~50s to wake) · **Demo video:** [`bolo-demo.mp4`](bolo-demo.mp4) (72s, recorded automatically in Chrome with a fake camera and microphone)

## How it works

```mermaid
flowchart LR
  A[Browser mic + camera<br/>AudioWorklet → 16kHz PCM16] -- WebSocket /ws --> B[FastAPI]
  B -- Live API --> C[Gemini 3.5 Transcribe Live]
  C -- interim + final text --> B -- live text --> A
  B -- on stop: transcript + timed segments --> D[(PostgreSQL)]
  A -- MediaRecorder webm --> B -- video bytes --> D
  E[History dashboard] -- REST CRUD, WebVTT, Range video --> B
  E -- /speech --> F[Piper TTS<br/>open source, CPU, voice per sentence]
```

1. **Capture:** an `AudioWorklet` converts mic audio to 16kHz PCM16 and streams 100ms chunks over a WebSocket. If video is on, a `MediaRecorder` records camera + mic at the same moment, so the video lines up with the caption timings.
2. **Transcribe:** FastAPI forwards the audio to `gemini-3.5-transcribe-live`, Gemini's dedicated real-time transcription model. The language picker sends BCP-47 hints such as `hi-IN,en-IN`; if none is picked, the model auto-detects any language, including switches mid-utterance. Partial text arrives while you speak (shown in grey, and as a live subtitle over the camera). Final text arrives when you pause.
3. **Caption timing:** the live endpoint doesn't return word timestamps. The server times each final segment by how much audio has streamed in, adjusted for the model's delay. Captions are then served as WebVTT, one cue per sentence.
4. **Clean finish:** when you press Stop, the server keeps feeding silence until the model's own voice detection finalizes the last sentence. Sending `audio_stream_end` straight away makes the model drop the last 1–2 seconds. If the browser disconnects mid-recording, whatever was already transcribed is still saved.
5. **Languages:** `langdetect` tags each sentence. The tags appear as language badges in the history list and are used to choose text-to-speech voices.
6. **Listen back:** [Piper](https://github.com/OHF-Voice/piper1-gpl), an open-source neural TTS model that runs on CPU. **Each sentence is read by a voice for its own language.** Hindi and English voices are pre-downloaded. Other languages download once from Piper's official voice index, which covers about 50 languages. Languages without a Piper voice (e.g. Tamil) are skipped and you're told which ones. If the server can't produce any audio, the browser's `speechSynthesis` reads the text instead. Synthesized audio is cached in Postgres and pre-generated in the background right after each save, so Listen is usually instant. It is regenerated only when the text changes.

  **Memory:** Piper peaks at about 450MB, and Render's free instance has 512MB, so loading a second voice got the whole app killed (verified in testing). At startup the app reads the container's memory limit. Below 1GB, server TTS is turned off and the browser's `speechSynthesis` reads the text instead. With 1GB or more (locally, or any bigger container host via the included `Dockerfile`), Piper runs. You can force it either way with `PIPER_TTS=on|off`.

The Gemini API key stays on the server and never reaches the browser.

## Stack

| Layer | Choice |
|---|---|
| Backend | Python 3.12, FastAPI, SQLAlchemy 2 |
| Speech to text | Gemini Live API, `gemini-3.5-transcribe-live` |
| Text to speech | Piper (open source); browser `speechSynthesis` as fallback |
| Database | PostgreSQL (Neon in production). Videos are stored in a separate `videos` table |
| Frontend | One HTML file, plain JS, no build step |
| Hosting | Render (free web service) |

## API

| Method | Path | |
|---|---|---|
| `WS` | `/ws?langs=hi-IN,en-IN` | Send binary PCM16 16kHz frames, then `"stop"`. Receives `ready`, `interim`, `final`, `saved`, `error`. If `langs` is empty, the language is auto-detected |
| `GET` | `/api/transcriptions?q=&limit=&offset=` | List and search |
| `POST` | `/api/transcriptions` | Create `{title?, text}` |
| `GET` | `/api/transcriptions/{id}` | Read one |
| `PUT` | `/api/transcriptions/{id}` | Update `{title?, text}`. Captions are re-spread over the edited text |
| `DELETE` | `/api/transcriptions/{id}` | Delete, along with its video |
| `PUT` | `/api/transcriptions/{id}/video` | Raw `video/*` body, max 40MB |
| `GET` | `/api/transcriptions/{id}/video` | Supports HTTP Range, so seeking and Safari playback work |
| `GET` | `/api/transcriptions/{id}/captions.vtt` | WebVTT captions |
| `GET` | `/api/transcriptions/{id}/speech` | WAV audio. The `X-Skipped-Languages` header lists languages that had no voice |

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m piper.download_voices --data-dir voices hi_IN-priyamvada-medium en_US-lessac-medium
cp .env.example .env   # add GEMINI_API_KEY and DATABASE_URL
uvicorn main:app --env-file .env --reload
```

Open http://localhost:8000 in Chrome. Pick a language (or leave it on auto-detect), optionally turn on **Record video**, and press **Space** or click the mic button.

Tests (they use SQLite, so no Postgres is needed): `pip install pytest httpx && pytest -q`

## Deploy (Render + Neon)

1. Create a free Postgres database on [Neon](https://neon.tech) and copy its connection string.
2. On Render, choose **New → Blueprint**, pick this repo, and it reads `render.yaml`.
3. Fill in `GEMINI_API_KEY` and `DATABASE_URL` when Render asks for them.

The free tier sleeps when idle, so the first request after a while takes about 30–50 seconds.

**Docker (any host with ≥1GB RAM, where Piper TTS runs):** `docker build -t bolo-stt . && docker run -p 7860:7860 --env-file .env bolo-stt`

## Notes and limits

- **Video storage:** videos live in Postgres because Render's free disk is wiped on every restart. That's fine at demo scale (600kbps is about 4.5MB per minute). For real traffic, move them to S3 or R2 and keep only a URL in the table.
- **Synthetic test voices:** on clips generated with macOS text-to-speech voices, the model sometimes drops the first or last word of a segment. This also happens when calling the model directly, so it isn't caused by the proxy.
- **Session length:** one Gemini Live session lasts about 15 minutes. Text to speech reads the first 3,000 characters, and the Japanese Piper voice needs `pyopenjtalk`, which isn't installed, so Japanese is skipped.
- **No authentication:** this is a single-user demo, so anyone with the link shares one history and one API quota.
