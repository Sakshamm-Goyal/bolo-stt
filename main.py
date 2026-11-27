"""Bolo: real-time multilingual speech to text, with optional video recording.

Browser mic (+camera) -> /ws (PCM16 @ 16kHz) -> Gemini Live transcription -> live text back
-> transcript + timed captions saved to Postgres; the recorded video is uploaded next to it.
"""
import asyncio
import gc
import hashlib
import io
import json
import logging
import os
import re
import threading
import wave
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from langdetect import DetectorFactory, LangDetectException, detect_langs
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import (
    JSON, DateTime, ForeignKey, LargeBinary, String, Text, create_engine, delete, func, or_, select, update,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

log = logging.getLogger("bolo")
ROOT = Path(__file__).parent
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-transcribe-live")
BYTES_PER_SEC = 16000 * 2  # 16kHz mono PCM16
MAX_CHUNK = 64 * 1024
SILENCE_100MS = b"\0\0" * 1600
CAPTION_LAG = 0.6  # seconds Gemini typically trails the audio; shifts caption timings back
VIDEO_MAX = 40 * 1024 * 1024  # ~8 min at the 600kbps the browser records at
TTS_MAX_CHARS = 3000  # ponytail: CPU TTS on a free instance; chunk + stream if longer reads matter
LANG_CODE = re.compile(r"^[a-z]{2,3}(-[A-Z]{2})?$")
DetectorFactory.seed = 0  # deterministic language detection


# ---------- text helpers ----------
SENTENCE = re.compile(r"[^.!?।。！？]+[.!?।。！？]*")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE.findall(text) if s.strip()]


def fix_spacing(text: str) -> str:
    """Gemini glues sentences across a language switch ('है।Now'); add the missing space.
    Only before a capital or non-Latin letter, so 'Node.js' and '3.5' are left alone."""
    return re.sub(r"([.!?।])(?=[A-ZͰ-￿])", r"\1 ", text)


def detect_lang(text: str) -> str | None:
    try:
        best = detect_langs(text)[0]
    except LangDetectException:
        return None
    return best.lang.split("-")[0] if best.prob >= 0.8 else None  # 'zh-cn' -> 'zh'


def languages_of(text: str) -> list[str]:
    counts = Counter()
    for s in sentences(text):
        if lang := detect_lang(s):
            counts[lang] += len(s)
    return [lang for lang, _ in counts.most_common()]


def auto_title(text: str) -> str:
    words = text.split()
    return " ".join(words[:8]) + ("…" if len(words) > 8 else "")


def vtt_time(sec: float) -> str:
    m, s = divmod(max(sec, 0), 60)
    return f"{int(m // 60):02}:{int(m % 60):02}:{s:06.3f}"


def to_vtt(segments: list[dict]) -> str:
    """One cue per sentence; time inside a segment is split by sentence length."""
    out = ["WEBVTT", ""]
    for seg in segments:
        parts = sentences(seg["text"]) or [seg["text"]]
        total = sum(map(len, parts)) or 1
        t, span = seg["start"], max(seg["end"] - seg["start"], 0.5)
        for p in parts:
            d = span * len(p) / total
            out += [f"{vtt_time(t)} --> {vtt_time(t + d)}", p, ""]
            t += d
    return "\n".join(out)


# ---------- database ----------
DB_URL = re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", os.environ["DATABASE_URL"])
engine = create_engine(DB_URL, pool_pre_ping=True)  # pre_ping: Neon drops idle connections


class Base(DeclarativeBase):
    pass


class Transcription(Base):
    __tablename__ = "transcriptions"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    text: Mapped[str] = mapped_column(Text)
    duration_sec: Mapped[float] = mapped_column(default=0)
    languages: Mapped[list] = mapped_column(JSON, default=list)
    segments: Mapped[list] = mapped_column(JSON, default=list)  # [{start, end, text}] for captions
    has_video: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Video(Base):
    """Kept out of `transcriptions` so listing never loads video bytes."""

    __tablename__ = "videos"
    transcription_id: Mapped[int] = mapped_column(
        ForeignKey("transcriptions.id", ondelete="CASCADE"), primary_key=True
    )
    mime: Mapped[str] = mapped_column(String(100))
    # ponytail: video bytes in Postgres (Render's disk is wiped on restart); move to S3/R2 past demo scale
    data: Mapped[bytes] = mapped_column(LargeBinary)


class Speech(Base):
    """Cached TTS audio: CPU synthesis takes ~30s on Render's free 0.1 CPU, so do it once per text."""

    __tablename__ = "speech"
    transcription_id: Mapped[int] = mapped_column(
        ForeignKey("transcriptions.id", ondelete="CASCADE"), primary_key=True
    )
    text_hash: Mapped[str] = mapped_column(String(64))  # stale after an edit -> regenerate
    skipped: Mapped[str] = mapped_column(String(200), default="")
    wav: Mapped[bytes] = mapped_column(LargeBinary)


Base.metadata.create_all(engine)  # ponytail: no migrations; add Alembic when the schema changes


class TranscriptionIn(BaseModel):
    title: str = Field("", max_length=200)
    text: str = Field(min_length=1, max_length=100_000)


class TranscriptionOut(TranscriptionIn):
    model_config = ConfigDict(from_attributes=True)
    id: int
    duration_sec: float
    languages: list[str]
    has_video: bool
    created_at: datetime
    updated_at: datetime


def create_row(data: TranscriptionIn, duration_sec: float = 0, segments: list | None = None) -> dict:
    text = data.text.strip()
    with Session(engine) as db:
        row = Transcription(
            title=data.title.strip() or auto_title(text),
            text=text,
            duration_sec=duration_sec,
            languages=languages_of(text),
            segments=segments or [],
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return TranscriptionOut.model_validate(row).model_dump(mode="json")


# ---------- REST: CRUD ----------
app = FastAPI(title="Bolo – Speech to Text")


@app.get("/api/transcriptions", response_model=list[TranscriptionOut])
def list_transcriptions(q: str = "", limit: int = 50, offset: int = 0):
    stmt = select(Transcription).order_by(Transcription.created_at.desc(), Transcription.id.desc())
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Transcription.title.ilike(like), Transcription.text.ilike(like)))
    with Session(engine) as db:
        return db.scalars(stmt.limit(min(limit, 200)).offset(offset)).all()


@app.post("/api/transcriptions", response_model=TranscriptionOut, status_code=201)
def create_transcription(data: TranscriptionIn, background: BackgroundTasks):
    item = create_row(data)
    background.add_task(warm_speech, item["id"])
    return item


def get_or_404(db: Session, item_id: int) -> Transcription:
    row = db.get(Transcription, item_id)
    if not row:
        raise HTTPException(404, "Transcription not found")
    return row


@app.get("/api/transcriptions/{item_id}", response_model=TranscriptionOut)
def get_transcription(item_id: int):
    with Session(engine) as db:
        return get_or_404(db, item_id)


@app.put("/api/transcriptions/{item_id}", response_model=TranscriptionOut)
def update_transcription(item_id: int, data: TranscriptionIn, background: BackgroundTasks):
    text = data.text.strip()
    with Session(engine) as db:
        row = get_or_404(db, item_id)
        if text != row.text:
            background.add_task(warm_speech, item_id)
            row.languages = languages_of(text)
            if row.segments:  # keep captions in sync: spread the edited text over the original span
                row.segments = [{"start": row.segments[0]["start"], "end": row.segments[-1]["end"], "text": text}]
        row.title = data.title.strip() or auto_title(text)
        row.text = text
        db.commit()
        db.refresh(row)
        return row


@app.delete("/api/transcriptions/{item_id}", status_code=204)
def delete_transcription(item_id: int):
    with Session(engine) as db:
        row = get_or_404(db, item_id)
        for table in (Video, Speech):  # explicit: SQLite ignores FK cascades
            db.execute(delete(table).where(table.transcription_id == item_id))
        db.delete(row)
        db.commit()


@app.get("/api/transcriptions/{item_id}/captions.vtt")
def captions(item_id: int):
    with Session(engine) as db:
        segments = get_or_404(db, item_id).segments
    return Response(to_vtt(segments), media_type="text/vtt")


# ---------- Video ----------
@app.put("/api/transcriptions/{item_id}/video", status_code=204)
async def upload_video(item_id: int, request: Request):
    mime = request.headers.get("content-type", "").split(";")[0].strip()
    if not mime.startswith("video/"):
        raise HTTPException(415, "Expected a video/* body")
    if int(request.headers.get("content-length") or 0) > VIDEO_MAX:
        raise HTTPException(413, "Video too large")
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > VIDEO_MAX:
            raise HTTPException(413, "Video too large")
    if not data:
        raise HTTPException(400, "Empty video")

    def save():
        with Session(engine) as db:
            get_or_404(db, item_id)
            db.merge(Video(transcription_id=item_id, mime=mime, data=bytes(data)))
            # updated_at kept as-is: attaching a video isn't an edit (UI shows "edited" from it)
            db.execute(
                update(Transcription)
                .where(Transcription.id == item_id)
                .values(has_video=True, updated_at=Transcription.updated_at)
            )
            db.commit()

    await asyncio.to_thread(save)


@app.get("/api/transcriptions/{item_id}/video")
def get_video(item_id: int, request: Request):
    with Session(engine) as db:
        video = db.get(Video, item_id)
        if not video:
            raise HTTPException(404, "No video for this transcription")
        data, mime = video.data, video.mime
    size = len(data)
    headers = {"Accept-Ranges": "bytes"}
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", request.headers.get("range", ""))
    if not m or not (m[1] or m[2]):
        return Response(data, media_type=mime, headers=headers)
    # Range support: needed for seeking, and Safari won't play video without it.
    start, end = (int(m[1]), int(m[2]) if m[2] else size - 1) if m[1] else (size - int(m[2]), size - 1)
    end = min(end, size - 1)
    if start < 0 or start > end:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return Response(data[start : end + 1], status_code=206, media_type=mime, headers=headers)


# ---------- Text to speech (Piper, open source, runs on CPU) ----------
VOICE_DIR = ROOT / "voices"
PREFERRED = {"hi": "hi_IN-priyamvada-medium", "en": "en_US-lessac-medium"}  # pre-downloaded at build
QUALITY = {"medium": 0, "high": 1, "low": 2, "x_low": 3}
TTS_RATE = 22050
voice_lock = threading.Lock()  # ponytail: global lock; serializes first-use voice downloads


@lru_cache(maxsize=1)
def voice_catalog() -> dict[str, str]:
    """Language family ('es') -> best Piper voice, from Piper's official voice index."""
    from piper.download_voices import VOICES_JSON

    try:
        with urlopen(VOICES_JSON, timeout=10) as r:
            voices = json.load(r)
    except Exception:
        log.exception("Could not fetch Piper voice index; using pre-downloaded voices only")
        return PREFERRED
    best: dict[str, str] = {}
    for name, v in voices.items():
        fam = v["language"]["family"]
        if fam not in best or QUALITY.get(v["quality"], 9) < QUALITY.get(voices[best[fam]]["quality"], 9):
            best[fam] = name
    return best | PREFERRED


current_voice: dict = {"name": None, "voice": None}


def load_voice(name: str):
    """One voice in RAM at a time, and the old one is freed *before* the next loads:
    two loaded voices push Render's free 512MB instance out of memory."""
    if current_voice["name"] == name:
        return current_voice["voice"]
    from piper import PiperVoice  # lazy: STT/CRUD still work if Piper is broken
    from piper.download_voices import download_voice

    current_voice.update(name=None, voice=None)
    gc.collect()
    path = VOICE_DIR / f"{name}.onnx"
    with voice_lock:
        if not path.exists():
            download_voice(name, VOICE_DIR)  # first use of a language: ~60MB download
    kwargs = {"espeak_data_dir": os.environ["ESPEAK_DATA_DIR"]} if os.getenv("ESPEAK_DATA_DIR") else {}
    current_voice.update(name=name, voice=PiperVoice.load(path, **kwargs))
    return current_voice["voice"]


def synthesize(text: str) -> tuple[bytes, list[str]]:
    """Each sentence is read by a voice for its own language. Returns (wav, skipped languages)."""
    import numpy as np

    catalog, pcm, skipped = voice_catalog(), [], set()
    for sent in sentences(text) or [text]:
        lang = detect_lang(sent) or "en"
        if lang not in catalog:
            skipped.add(lang)
            continue
        try:  # one broken voice (e.g. Japanese needs pyopenjtalk) mustn't silence the rest
            chunks = list(load_voice(catalog[lang]).synthesize(sent))
        except Exception:
            log.exception("Piper voice %s failed", catalog[lang])
            skipped.add(lang)
            continue
        for chunk in chunks:
            audio = chunk.audio_int16_array
            if chunk.sample_rate != TTS_RATE:  # low-quality voices are 16kHz
                x = np.arange(0, len(audio), chunk.sample_rate / TTS_RATE)
                audio = np.interp(x, np.arange(len(audio)), audio).astype(np.int16)
            pcm.append(audio.tobytes())
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TTS_RATE)
        w.writeframes(b"".join(pcm))
    return (buf.getvalue() if pcm else b""), sorted(skipped)


tts_lock = threading.Lock()  # one synthesis at a time: there is one slow CPU, and waiters then hit the cache


def piper_fits() -> bool:
    """Piper peaks at ~450MB on Linux; under a 1GB container limit (Render free = 512MB) it gets
    the whole app OOM-killed, so there the browser's own voice is used instead.
    PIPER_TTS=on|off overrides the check."""
    if os.getenv("PIPER_TTS") in ("on", "off"):
        return os.getenv("PIPER_TTS") == "on"
    for limit_file in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            limit = Path(limit_file).read_text().strip()
        except OSError:
            continue
        return limit == "max" or int(limit) >= 1_000_000_000
    return True  # no container limit visible (macOS, bare metal)


PIPER_ENABLED = piper_fits()
log.warning("Piper TTS %s", "enabled" if PIPER_ENABLED else "disabled (low memory): browser voice fallback")


def speech_for(item_id: int) -> tuple[bytes, list[str]]:
    """TTS audio for an item, synthesized once per text and cached in Postgres."""
    with tts_lock:
        with Session(engine) as db:
            text = get_or_404(db, item_id).text[:TTS_MAX_CHARS]
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            cached = db.get(Speech, item_id)
            if cached and cached.text_hash == text_hash:
                return cached.wav, [s for s in cached.skipped.split(",") if s]
        audio, skipped = synthesize(text)
        if audio:
            with Session(engine) as db:
                db.merge(Speech(transcription_id=item_id, text_hash=text_hash, skipped=",".join(skipped), wav=audio))
                db.commit()
        return audio, skipped


def warm_speech(item_id: int):
    """Pre-generate TTS right after a save, so Listen is usually instant."""
    if not PIPER_ENABLED:
        return
    try:
        speech_for(item_id)
    except Exception:
        log.exception("Background TTS for %s failed", item_id)


@app.get("/api/transcriptions/{item_id}/speech")
def speak_transcription(item_id: int):
    if not PIPER_ENABLED:
        raise HTTPException(503, "Server TTS disabled on this instance", headers={"X-Skipped-Languages": ""})
    try:
        audio, skipped = speech_for(item_id)
    except HTTPException:
        raise
    except Exception:
        log.exception("TTS failed")
        audio, skipped = b"", []
    if not audio:  # frontend falls back to the browser's speechSynthesis
        raise HTTPException(503, "No open-source voice available", headers={"X-Skipped-Languages": ",".join(skipped)})
    return Response(audio, media_type="audio/wav", headers={"X-Skipped-Languages": ",".join(skipped)})


# ---------- WebSocket: live transcription ----------
async def read_gemini(session, ws: WebSocket, segments: list[dict], state: dict):
    """Relay Gemini transcription events to the browser, timing each final segment."""

    def pos() -> float:  # seconds of audio streamed so far, minus model lag
        return max(state["bytes"] / BYTES_PER_SEC - CAPTION_LAG, 0)

    while True:
        got_any = False
        async for msg in session.receive():  # yields one turn, then returns
            got_any = True
            sc = msg.server_content
            if not sc:
                continue
            if sc.interim_input_transcription and sc.interim_input_transcription.text:
                if state["seg_start"] is None:
                    state["seg_start"] = pos()
                await ws.send_json({"type": "interim", "text": sc.interim_input_transcription.text})
            if sc.input_transcription and sc.input_transcription.text:
                text = fix_spacing(sc.input_transcription.text.strip())
                start = state["seg_start"] if state["seg_start"] is not None else max(pos() - 1, 0)
                segments.append({"start": round(start, 2), "end": round(max(pos(), start + 0.5), 2), "text": text})
                state["seg_start"] = None
                await ws.send_json({"type": "final", "text": text})
        if not got_any:  # upstream closed
            return


async def forward_audio(ws: WebSocket, session, reader: asyncio.Task, state: dict):
    """Browser -> Gemini until the user says stop."""
    while not reader.done():
        msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            raise WebSocketDisconnect()
        chunk = msg.get("bytes")
        if chunk and len(chunk) <= MAX_CHUNK and len(chunk) % 2 == 0:
            state["bytes"] += len(chunk)
            await session.send_realtime_input(audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000"))
        elif msg.get("text") == "stop":
            return


async def flush(session, reader: asyncio.Task, state: dict):
    """Finish the last utterance before closing.

    audio_stream_end alone makes the model drop audio it hasn't processed yet (the last 1-2s).
    Instead feed silence so its own VAD hears the pause and finalizes: ≥1.5s, until nothing is
    pending, ≤6s.
    """
    silence = types.Blob(data=SILENCE_100MS, mime_type="audio/pcm;rate=16000")
    for i in range(60):
        if reader.done() or (i >= 15 and state["seg_start"] is None):
            break
        await session.send_realtime_input(audio=silence)
        await asyncio.sleep(0.1)
    await session.send_realtime_input(audio_stream_end=True)
    for _ in range(20):  # a final may still be in flight
        if reader.done() or state["seg_start"] is None:
            break
        await asyncio.sleep(0.1)


async def safe_send(ws: WebSocket, payload: dict):
    try:
        await ws.send_json(payload)
    except Exception:
        pass


@app.websocket("/ws")
async def live_transcribe(ws: WebSocket, langs: str = ""):
    """`langs`: comma-separated BCP-47 hints (e.g. 'hi-IN,en-IN'); empty = auto-detect any language."""
    await ws.accept()
    codes = [c for c in langs.split(",") if LANG_CODE.match(c)][:5]
    config = types.LiveConnectConfig(
        response_modalities=["TEXT"],
        input_audio_transcription=types.AudioTranscriptionConfig(language_codes=codes),
    )
    segments: list[dict] = []
    state = {"seg_start": None, "bytes": 0}
    disconnected = False
    try:
        client = genai.Client(http_options={"api_version": "v1beta"})
        async with client.aio.live.connect(model=MODEL, config=config) as session:
            await ws.send_json({"type": "ready"})
            reader = asyncio.create_task(read_gemini(session, ws, segments, state))
            try:
                await forward_audio(ws, session, reader, state)
                await flush(session, reader, state)
                if reader.done() and not reader.cancelled() and reader.exception():
                    raise reader.exception()
            finally:
                reader.cancel()
    except WebSocketDisconnect:
        disconnected = True
    except Exception:
        log.exception("Live transcription failed")
        await safe_send(ws, {"type": "error", "message": "Transcription service error. Please try again."})

    # Save whatever was transcribed, even if the browser dropped mid-way (no lost speech).
    item = None
    if segments:
        text = " ".join(s["text"] for s in segments)
        item = await asyncio.to_thread(
            create_row, TranscriptionIn(text=text), round(state["bytes"] / BYTES_PER_SEC, 1), segments
        )
        asyncio.get_running_loop().run_in_executor(None, warm_speech, item["id"])  # fire and forget
    if not disconnected:
        await safe_send(ws, {"type": "saved", "item": item})
        try:
            await ws.close()
        except Exception:
            pass


@app.get("/healthz")
def healthz():
    return {"ok": True}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
