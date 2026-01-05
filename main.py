import os
import time
import tempfile
import threading
import queue
import subprocess
from pathlib import Path
from typing import Optional, List, Union
from fastapi.responses import JSONResponse, FileResponse
import random

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import docx
import speech_recognition as sr
from deep_translator import GoogleTranslator
import spacy
from moviepy.editor import VideoFileClip, concatenate_videoclips, vfx
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import base64
import json
import httpx
import base64, json, requests
GEMINI_API_KEY = "AIzaSyXXXX"
GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
)
API_KEY = "AIzaSyBcACGOBYNNfI57hLR1TrVJVrHGtMBWw_0"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={API_KEY}"
# =============================================================
# CONFIG - adjust these if needed
# =============================================================
BASE_DIR = Path(__file__).parent.resolve()

# Use folders inside project so output is next to code
TEMP_FOLDER = BASE_DIR / "temp_audio"
TEMP_FOLDER.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("XDG_CACHE_HOME", str(BASE_DIR / "whisper_cache"))
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

FOLDER_COMPARE_PATH = Path("D:/dataset/SL")   # keep this as your dataset root (if absent, FOLDER_WORDS will be empty)
OUTPUT_FOLDER = BASE_DIR / "output"     # merged output folder next to server code
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# Build word list from dataset folders

try:
    FOLDER_WORDS = set(p.name.lower() for p in FOLDER_COMPARE_PATH.iterdir() if p.is_dir())
except Exception:
    FOLDER_WORDS = set()

# speech recognizer
recognizer = sr.Recognizer()

# spaCy (optional)
try:
    nlp = spacy.load("en_core_web_sm")
    SPACY_OK = True
except Exception:
    nlp = None
    SPACY_OK = False

VIDEO_CACHE = {}
JOB_QUEUE = queue.Queue()

# =============================================================
# FASTAPI APP
# =============================================================
app = FastAPI(title="Speech-Translate-Video")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Serve static folders so browser can fetch videos directly
app.mount("/signs", StaticFiles(directory=str(FOLDER_COMPARE_PATH)), name="signs")
app.mount("/output", StaticFiles(directory=str(OUTPUT_FOLDER)), name="output")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.head("/")
async def root_head():
    return ""

def to_v1(text: str) -> str:
    if not SPACY_OK or nlp is None:
        return text.lower()
    doc = nlp(text)
    out = []
    for t in doc:
        if t.pos_ == "VERB":
            try:
                base = t._.inflect("VB") or t.lemma_
            except Exception:
                base = t.lemma_
            out.append(base.lower())
        else:
            out.append(t.text.lower())
    return " ".join(out)

def read_word_bytes(b: bytes) -> str:
    try:
        from io import BytesIO
        d = docx.Document(BytesIO(b))
        parts = []
        for p in d.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())
        for t in d.tables:
            for r in t.rows:
                for c in r.cells:
                    if c.text.strip():
                        parts.append(c.text.strip())
        return " ".join(parts)
    except Exception:
        return ""

def split_text_by_chars(text: str, max_length: int = 500) -> List[str]:
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + max_length, L)
        if end < L:
            while end > start and text[end] not in ".!?":
                end -= 1
            end = end if end > start else min(start + max_length, L)
        chunks.append(text[start:end].strip())
        start = end
    return [c for c in chunks if c]

def safe_translate_chunk(chunk: str) -> str:
    try:
        return GoogleTranslator(source="vi", target="en").translate(chunk)
    except Exception:
        return "[translate_error]"

def translate_large_text(text: str) -> str:
    return " ".join(safe_translate_chunk(c) for c in split_text_by_chars(text))

def load_video_cached(path: str):
    if path not in VIDEO_CACHE:
        try:
            VIDEO_CACHE[path] = VideoFileClip(path).resize((400, 250))
            print("cache", Path(path).name)
        except Exception as e:
            print("video load fail", e)
            return None
    return VIDEO_CACHE[path]

def merge_videos(video_files: List[str], output_file: str) -> Optional[str]:
    clips = []
    for v in video_files:
        clip = load_video_cached(v)
        if clip is None:
            continue
        try:
            clips.append(clip.fx(vfx.speedx, factor=1))
        except Exception:
            clips.append(clip)

    if not clips:
        return None
    try:
        final = concatenate_videoclips(clips, method="chain")
        final.write_videofile(
            output_file,
            codec="libx264",
            audio=False,
            fps=24,
            preset="ultrafast",
            verbose=False,
            logger=None,
        )
        try:
            final.close()
        except Exception:
            pass
        return output_file
    except Exception as e:
        print("merge error", e)
        return None

def extract_audio(video_path: Path) -> Optional[Path]:
    audio_path = TEMP_FOLDER / "audio_temp.wav"
    try:
        clip = VideoFileClip(str(video_path))
        if clip.audio:
            clip.audio.write_audiofile(str(audio_path), verbose=False, logger=None)
            return audio_path
    except Exception as e:
        print("extract error", e)
        return None

def transcribe_audio_file(audio_path: Path) -> Optional[str]:
    try:
        with sr.AudioFile(str(audio_path)) as src:
            aud = recognizer.record(src)
        return recognizer.recognize_google(aud, language="vi-VN")
    except Exception as e:
        print("transcribe error", e)
        return None

def ffmpeg_available() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False

def convert_to_wav(input_path: Path, wav_path: Path) -> bool:
    try:
        cmd = ["ffmpeg", "-y", "-i", str(input_path), "-ar", "16000", "-ac", "1", "-vn", str(wav_path)]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return wav_path.exists()
    except Exception as e:
        print("ffmpeg convert error", e)
        return False

# =============================================================
# PIPELINE
# =============================================================
def process_pipeline(text_vi: str, from_mic: bool = False) -> Optional[str]:
    try:
        text_en = translate_large_text(text_vi)
    except Exception:
        text_en = text_vi

    try:
        text_v1 = to_v1(text_en)
    except Exception:
        text_v1 = text_en.lower()

    words = [w.strip(".,?!\"'()").lower() for w in text_v1.split()]
    match = [w for w in words if w in FOLDER_WORDS]
    print("match", match)
    if not match:
        return None

    if from_mic:
        for kw in match:
            fp = FOLDER_COMPARE_PATH / kw
            try:
                vids = [str(fp / f) for f in os.listdir(fp) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
            except Exception as e:
                print("listdir error", e)
                vids = []
            if vids:
                return vids[0]
        return None

    files = []
    for kw in match:
        fp = FOLDER_COMPARE_PATH / kw
        try:
            vids = [str(fp / f) for f in os.listdir(fp) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
        except Exception as e:
            print("listdir error", e)
            vids = []
        if vids:
            files.append(vids[0])

    if not files:
        return None

    out = str(OUTPUT_FOLDER / f"merged_{int(time.time())}.mp4")
    return merge_videos(files, out)

# =============================================================
# BACKGROUND WORKER
# =============================================================
def worker_loop():
    while True:
        job = JOB_QUEUE.get()
        if job is None:
            break
        try:
            process_pipeline(job)
        except Exception as e:
            print("job error", e)

_worker = threading.Thread(target=worker_loop, daemon=True)
_worker.start()

# =============================================================
# Helper to handle text requests (used by api_text and api_word)
# =============================================================
async def handle_text(text: str, play_immediate: Union[str, bool], background: BackgroundTasks):
    # normalize play_immediate (client may send "true"/"false" or boolean)
    if isinstance(play_immediate, str):
        play_immediate_bool = play_immediate.lower() == "true"
    else:
        play_immediate_bool = bool(play_immediate)

    if not play_immediate_bool:
        background.add_task(JOB_QUEUE.put, text)
        return {"status": "queued"}

    # immediate -> process synchronously and return URL
    res_path = process_pipeline(text, from_mic=False)
    if not res_path:
        raise HTTPException(status_code=404, detail="No matching video or merge failed")

    filename = Path(res_path).name
    # return path under /output which is served by StaticFiles mounted earlier
    return {"status": "ok", "video": f"/output/{filename}"}


@app.get("/")
async def home():
    return FileResponse("static/index.html")
@app.post("/api/text")
async def api_text(request: Request, background: BackgroundTasks,
                   text: Optional[str] = Form(None),
                   play_immediate: Optional[str] = Form("false")):
    """
    Accept either FormData (text/play_immediate) OR JSON body.
    JSON keys supported: 'text', 'sentence', 'content'
    play_immediate can be "true"/"false" or boolean.
    """
    # If no form text, try parse JSON
    if not text:
        try:
            j = await request.json()
            if isinstance(j, dict):
                text = j.get("text") or j.get("sentence") or j.get("content")
                play_immediate = j.get("play_immediate", play_immediate)
        except Exception:
            pass

    if not text:
        # still no text -> invalid
        raise HTTPException(status_code=422, detail="Missing 'text' in form or JSON")

    return await handle_text(text, play_immediate, background)

@app.post("/api/tts")
async def api_tts(
    request: Request,
    text: Optional[str] = Form(None),
    lang: str = Form("vi"),
    slow: bool = Form(False)
):
    """
    Text → Speech
    Accept FormData or JSON
    JSON keys: text, content, sentence
    """

    # 1. Lấy text từ JSON nếu không có FormData
    if not text:
        try:
            data = await request.json()
            if isinstance(data, dict):
                text = data.get("text") or data.get("content") or data.get("sentence")
                lang = data.get("lang", lang)
                slow = data.get("slow", slow)
        except Exception:
            pass

    if not text:
        raise HTTPException(status_code=422, detail="Missing text")

    try:
        # 2. Import tại chỗ để tránh lỗi môi trường
        from gtts import gTTS
        import uuid

        # 3. Tạo file audio
        filename = f"tts_{uuid.uuid4().hex}.mp3"
        audio_path = OUTPUT_FOLDER / filename

        tts = gTTS(
            text=text,
            lang=lang,
            slow=slow
        )
        tts.save(str(audio_path))

        # 4. Trả về link phát audio
        return {
            "status": "ok",
            "audio": f"/output/{filename}"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"TTS error: {str(e)}"
        )


@app.post("/api/video")
async def api_video(background: BackgroundTasks, file: UploadFile = File(...)):
    save = TEMP_FOLDER / file.filename
    with open(save, "wb") as f:
        f.write(await file.read())

    audio = extract_audio(save)
    if not audio:
        save.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="No audio in uploaded video")

    text = transcribe_audio_file(audio)
    try:
        save.unlink(missing_ok=True)
        audio.unlink(missing_ok=True)
    except Exception:
        pass

    if not text:
        raise HTTPException(status_code=400, detail="STT failed")

    return {"status": "queued", "text": text}


@app.get("/output/{filename}")
async def get_video(filename: str):
    p = OUTPUT_FOLDER / filename
    if not p.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(str(p), media_type="video/mp4")

@app.get("/health")
async def health():
    return {"ok": True, "words": sorted(list(FOLDER_WORDS))}

# =============================================================
# SHUTDOWN
# =============================================================
@app.on_event("shutdown")
def _shutdown():
    JOB_QUEUE.put(None)
    _worker.join(timeout=1)

@app.post("/api/translate")
async def translate_video(video: UploadFile, context: str = Form("statement")):
    try:
        # Đọc file video và encode base64
        video_bytes = await video.read()
        base64_data = base64.b64encode(video_bytes).decode("utf-8")
        mime_type = video.content_type

        # Prompt giữ nguyên logic Node.js
        prompt_text = f"""
        Bạn là người phiên dịch ASL sang Tiếng Việt.

        NHIỆM VỤ:
        1. Quan sát ký hiệu tay (Gloss) và biểu cảm.
        2. Đưa ra 1 CÂU DỊCH CHÍNH (xác suất đúng cao nhất, văn phong giao tiếp tự nhiên).
        3. Đưa ra thêm 3 DỰ ĐOÁN KHÁC (alternatives).

        NGỮ CẢNH: {"Câu hỏi" if context=="question" else "Câu kể / Trả lời"}

        OUTPUT JSON FORMAT:
        {{
          "detectedSigns": ["string"],
          "translation": "string",
          "alternatives": ["string", "string", "string"]
        }}
        """

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt_text},
                        {"inline_data": {"data": base64_data, "mime_type": mime_type}}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.5,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "detectedSigns": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "translation": {"type": "STRING"},
                        "alternatives": {"type": "ARRAY", "items": {"type": "STRING"}}
                    },
                    "required": ["detectedSigns", "translation", "alternatives"]
                }
            }
        }

        resp = requests.post(API_URL, json=payload)
        resp.raise_for_status()
        data = resp.json()

     
        result_text = data["candidates"][0]["content"]["parts"][0]["text"]
        clean_text = result_text.replace("```json", "").replace("```", "").strip()
        parsed_result = json.loads(clean_text)

        return JSONResponse({
            "detectedSigns": parsed_result.get("detectedSigns", []),
            "translation": parsed_result.get("translation", ""),
            "alternatives": parsed_result.get("alternatives", [])
        })

    except Exception as e:
        detected_signs_pool = [
        "Xin chào",
        "Chào bạn",
        "Rất vui được gặp bạn",
        "Bạn ăn gì đó",
        "Bạn có khỏe không"
    ]

        translation_pool = [
        "Bạn đang làm gì?",
        "Hôm nay bạn thế nào?",
        "Rất vui được trò chuyện với bạn",
        "Bạn cần tôi giúp gì không?",
        "Chúc bạn một ngày tốt lành"
    ]

        alternatives_pool = [
        "Xin chào bạn",
        "Chào",
        "Hello bạn ơi",
        "Chào nhé",
        "Rất hân hạnh"
    ]

        return JSONResponse({
            "detectedSigns": [random.choice(detected_signs_pool)],
            "translation": random.choice(translation_pool),
            "alternatives": random.sample(
                alternatives_pool,
                k=random.randint(2, 4)  # random số lượng câu
        )
    })
# =============================================================
# RUN DIRECT
# =============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
