import os, tempfile

os.environ["DATABASE_URL"] = "sqlite:///" + tempfile.mktemp(suffix=".db")
os.environ.setdefault("GEMINI_API_KEY", "test")

from fastapi.testclient import TestClient
import main
from main import app, auto_title, create_row, fix_spacing, languages_of, to_vtt, TranscriptionIn

synth_calls = []
main.synthesize = lambda text: (synth_calls.append(text), (b"RIFF" + text.encode(), ["ta"]))[1]  # no Piper/network in tests
c = TestClient(app)


def test_speech_is_cached_per_text():
    item = c.post("/api/transcriptions", json={"text": "Hello there."}).json()  # background pre-generation
    assert synth_calls[-1] == "Hello there."
    n = len(synth_calls)
    r = c.get(f"/api/transcriptions/{item['id']}/speech")
    assert r.content == b"RIFFHello there." and r.headers["x-skipped-languages"] == "ta"
    assert len(synth_calls) == n  # served from cache
    c.put(f"/api/transcriptions/{item['id']}", json={"text": "Changed."})
    assert c.get(f"/api/transcriptions/{item['id']}/speech").content == b"RIFFChanged."
    assert c.delete(f"/api/transcriptions/{item['id']}").status_code == 204


def test_crud():
    r = c.post("/api/transcriptions", json={"text": "  नमस्ते, aaj ka weather kaafi accha hai. Let's go for a walk today  "})
    assert r.status_code == 201, r.text
    item = r.json()
    assert item["title"] == "नमस्ते, aaj ka weather kaafi accha hai. Let's…"
    assert item["has_video"] is False
    assert c.get(f"/api/transcriptions/{item['id']}").json()["text"].startswith("नमस्ते")

    assert [i["id"] for i in c.get("/api/transcriptions", params={"q": "weather"}).json()] == [item["id"]]
    assert c.get("/api/transcriptions", params={"q": "nope"}).json() == []

    r = c.put(f"/api/transcriptions/{item['id']}", json={"title": "Walk", "text": "Bonjour, merci beaucoup et au revoir."})
    assert r.json()["title"] == "Walk" and r.json()["languages"] == ["fr"]

    assert c.post("/api/transcriptions", json={"text": ""}).status_code == 422
    assert c.delete(f"/api/transcriptions/{item['id']}").status_code == 204
    assert c.get(f"/api/transcriptions/{item['id']}").status_code == 404
    assert c.put(f"/api/transcriptions/{item['id']}", json={"text": "x"}).status_code == 404


def test_video_and_captions():
    segs = [{"start": 0.0, "end": 4.0, "text": "Hello there. Ok."}, {"start": 5.0, "end": 6.0, "text": "नमस्ते।"}]
    item = create_row(TranscriptionIn(text="Hello there. Ok. नमस्ते।"), 6, segs)
    base = f"/api/transcriptions/{item['id']}"
    video = bytes(range(256)) * 10

    assert c.put(base + "/video", content=b"x", headers={"Content-Type": "text/plain"}).status_code == 415
    assert c.get(base + "/video").status_code == 404
    assert c.put(base + "/video", content=video, headers={"Content-Type": "video/webm;codecs=vp9"}).status_code == 204
    after = c.get(base).json()
    assert after["has_video"] is True and after["updated_at"] == item["updated_at"]  # not an "edit"

    full = c.get(base + "/video")
    assert full.content == video and full.headers["content-type"] == "video/webm"
    part = c.get(base + "/video", headers={"Range": "bytes=10-19"})
    assert part.status_code == 206 and part.content == video[10:20]
    assert part.headers["content-range"] == f"bytes 10-19/{len(video)}"
    assert c.get(base + "/video", headers={"Range": "bytes=-5"}).content == video[-5:]
    assert c.get(base + "/video", headers={"Range": f"bytes={len(video)}-"}).status_code == 416

    vtt = c.get(base + "/captions.vtt").text
    assert vtt.startswith("WEBVTT") and "00:00:00.000 --> 00:00:03.200\nHello there." in vtt
    assert "00:00:05.000 --> 00:00:06.000\nनमस्ते।" in vtt

    assert c.delete(base).status_code == 204
    assert c.get(base + "/video").status_code == 404


def test_helpers():
    assert fix_spacing("यह demo है।Now let me.வணக்கம் Node.js 3.5") == "यह demo है। Now let me. வணக்கம் Node.js 3.5"
    assert languages_of("नमस्ते दोस्तों, यह एक डेमो है। Hola, ¿cómo estás? Esto funciona muy bien.")[:2] in (["es", "hi"], ["hi", "es"])
    assert auto_title("one two") == "one two"
    assert to_vtt([]) == "WEBVTT\n"
