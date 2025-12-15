import os
import tempfile
import threading
import queue
import time
import tkinter as tk
from tkinter import filedialog
import docx
import speech_recognition as sr
from deep_translator import GoogleTranslator
import spacy
import pyinflect
import cv2
from moviepy.editor import VideoFileClip, concatenate_videoclips
from moviepy.editor import vfx   # <<< THÊM DÒNG NÀY
from PIL import Image, ImageTk


# ================== CẤU HÌNH LƯU TẠM TRÊN Ổ D ==================
TEMP_FOLDER = r"D:\temp_audio"
os.makedirs(TEMP_FOLDER, exist_ok=True)
tempfile.tempdir = TEMP_FOLDER  # ép các thư viện dùng ổ D cho file temp

# Whisper cache nếu có (giữ cho tương thích nếu dùng sau)
os.environ["XDG_CACHE_HOME"] = r"D:\whisper_cache"
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)

# ================== ĐƯỜNG DẪN DATASET ==================
FOLDER_COMPARE_PATH = r"D:\dataset\SL"
OUTPUT_FOLDER = r"D:\dataset\output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# các thư mục chứa video theo từ khóa (lowercase)
FOLDER_WORDS = set()
try:
    FOLDER_WORDS = set(f.lower() for f in os.listdir(FOLDER_COMPARE_PATH)
                       if os.path.isdir(os.path.join(FOLDER_COMPARE_PATH, f)))
except Exception as e:
    print("Không tìm được folder dataset:", e)

# Load spaCy (nếu cài)
try:
    nlp = spacy.load("en_core_web_sm")
    SPACY_OK = True
except Exception:
    nlp = None
    SPACY_OK = False

recognizer = sr.Recognizer()
is_listening = False
q = queue.Queue()

# ===== GLOBAL VIDEO CACHE =====
VIDEO_CACHE = {}

# ================== Helper GUI ==================
def gui_print(msg):
    txt_output.after(0, lambda: txt_output.insert(tk.END, str(msg) + "\n"))
    txt_output.after(0, lambda: txt_output.see(tk.END))

# ================== NLP ==================
def to_v1(text):
    if not SPACY_OK:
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

# ================== Read Word ==================
def read_word(path):
    try:
        doc = docx.Document(path)
        parts = []
        for p in doc.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())
        for t in doc.tables:
            for r in t.rows:
                for c in r.cells:
                    if c.text.strip():
                        parts.append(c.text.strip())
        return " ".join(parts)
    except Exception as e:
        gui_print(f"⚠ Lỗi đọc Word: {e}")
        return ""

def open_word_file():
    stop_listen()
    path = filedialog.askopenfilename(filetypes=[("Word", "*.docx")])
    if path:
        threading.Thread(target=process_text_from_word, args=(path,), daemon=True).start()

def process_text_from_word(path):
    text = read_word(path)
    if text:
        q.put(text)
    else:
        gui_print("⚠ Word rỗng hoặc lỗi\n")

# ================== Video -> Audio ==================
def extract_audio(video_path):
    audio_path = os.path.join(TEMP_FOLDER, "audio_temp.wav")
    try:
        clip = VideoFileClip(video_path)
        if clip.audio:
            clip.audio.write_audiofile(audio_path, verbose=False, logger=None)
            return audio_path
        return None
    except Exception as e:
        print("extract_audio error:", e)
        return None

def record_from_video():
    stop_listen()
    path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv")])
    if path:
        threading.Thread(target=process_video, args=(path,), daemon=True).start()

def process_video(path):
    gui_print("🎬 Tách âm thanh...\n")
    audio = extract_audio(path)
    if not audio:
        gui_print("❌ Không tách được âm\n")
        return

    gui_print("🎙 Nhận dạng tiếng nói...\n")
    try:
        with sr.AudioFile(audio) as src:
            sound = recognizer.record(src)
        text = recognizer.recognize_google(sound, language="vi-VN")
    except Exception as e:
        print("process_video stt error:", e)
        text = None

    cleanup_temp()

    if text:
        q.put(text)
    else:
        gui_print("⚠ Nhận dạng thất bại\n")

# ================== Microphone ==================
def start_listen():
    global is_listening
    if is_listening:
        return
    is_listening = True
    gui_print("🎧 Đang nghe...\n")
    threading.Thread(target=listen_loop, daemon=True).start()

def stop_listen():
    global is_listening
    is_listening = False
    gui_print("⛔ Dừng nghe.\n")

def listen_loop():
    while is_listening:
        try:
            with sr.Microphone() as mic:
                recognizer.adjust_for_ambient_noise(mic, duration=0.4)
                audio = recognizer.listen(mic, phrase_time_limit=4)

            try:
                text = recognizer.recognize_google(audio, language="vi-VN")
            except sr.UnknownValueError:
                text = None
            except Exception as e:
                print("listen recognizer error:", e)
                text = None

            cleanup_temp()

            if text:
                q.put(text)
        except Exception as e:
            print("listen error:", e)
            time.sleep(0.2)

# ================== Queue Process ==================
def process_queue():
    while not q.empty():
        txt = q.get()
        threading.Thread(target=process_pipeline, args=(txt,), daemon=True).start()
    root.after(200, process_queue)

# ================== Video Cache & Merge ==================
def load_video_cached(path):
    if path not in VIDEO_CACHE:
        try:
            VIDEO_CACHE[path] = VideoFileClip(path).resize((400, 250))
            gui_print(f"🔁 Cache video: {os.path.basename(path)}")
        except Exception as e:
            print("Video load fail:", e)
            return None
    return VIDEO_CACHE[path]

def merge_videos(video_files, output_file):
    clips = []
    for v in video_files:
        clip = load_video_cached(v)
        if clip is not None:
            try:
                # 🚀 TĂNG TỐC X3 TRƯỚC KHI GHÉP
                fast_clip = clip.fx(vfx.speedx, factor=3)
                clips.append(fast_clip)
            except Exception as e:
                print("speedx error:", e)
                clips.append(clip)

    if not clips:
        return None

    try:
        # Ghép nhanh kiểu chain
        final = concatenate_videoclips(clips, method="chain")

        final.write_videofile(output_file,
                              codec="libx264",
                              audio=False,
                              fps=24,
                              preset="ultrafast",
                              verbose=False,
                              logger=None)

        return output_file
    except Exception as e:
        print("merge error:", e)
        return None


# ================== Translation helpers ==================
def split_text_by_chars(text, max_length=400):
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + max_length, L)
        if end < L:
            while end > start and text[end] not in ".!?":
                end -= 1
            if end == start:
                end = min(start + max_length, L)
            else:
                end += 1
        chunks.append(text[start:end].strip())
        start = end
    return [c for c in chunks if c]

def safe_translate_chunk(chunk, retries=3, delay=1.0):
    for attempt in range(retries):
        try:
            return GoogleTranslator(source='vi', target='en').translate(chunk)
        except Exception as e:
            print(f"translate error attempt {attempt+1}/{retries}: {e}")
            time.sleep(delay)
    return "[translate_error]"

def translate_large_text(text, max_chunk_chars=500):
    parts = split_text_by_chars(text, max_length=max_chunk_chars)
    gui_print(f"⚙ Chia thành {len(parts)} đoạn để dịch...")
    translated_parts = []
    for idx, p in enumerate(parts, 1):
        gui_print(f"➡ Dịch đoạn {idx}/{len(parts)} ...")
        t = safe_translate_chunk(p)
        translated_parts.append(t)
    result = " ".join([p for p in translated_parts if p])
    return result

# ================== Pipeline ==================
def process_pipeline(text_vi, from_mic=False):
    try:
        gui_print("\n🌐 Dịch (chia nhỏ)...\n")
        text_en = translate_large_text(text_vi, max_chunk_chars=1200)
    except Exception as e:
        print("translate pipeline error:", e)
        text_en = text_vi

    gui_print(f"EN: {text_en}\n")

    try:
        text_v1 = to_v1(text_en)
    except Exception as e:
        print("to_v1 error:", e)
        text_v1 = text_en.lower()
    gui_print(f"V1: {text_v1}\n")

    words = [w.strip(".,?!\"'").lower() for w in text_v1.split()]
    match = [w for w in words if w in FOLDER_WORDS]

    gui_print(f"📌 Match: {match}\n")

    if not match:
        gui_print("❌ Không tìm thấy từ\n")
        return

    # PHÂN BIỆT: nếu từ mic thì chiếu ngay, else ghép video
    if from_mic:
        for kw in match:
            fp = os.path.join(FOLDER_COMPARE_PATH, kw)
            try:
                vids = [os.path.join(fp, i) for i in os.listdir(fp)
                        if i.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
            except Exception as e:
                print("listdir error:", e)
                vids = []
            if vids:
                gui_print(f"▶ Phát video ngay cho từ khóa: {kw}\n")
                show_video_in_gui(vids[0])
    else:
        # Xử lý như cũ: lấy 1 video từ mỗi từ khóa → ghép
        files = []
        for kw in match:
            fp = os.path.join(FOLDER_COMPARE_PATH, kw)
            try:
                vids = [os.path.join(fp, i) for i in os.listdir(fp)
                        if i.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
            except Exception as e:
                print("listdir error:", e)
                vids = []
            if vids:
                files.append(vids[0])

        if not files:
            gui_print("❌ Không có video để ghép\n")
            return

        out = os.path.join(OUTPUT_FOLDER, f"merged_{int(time.time())}.mp4")
        gui_print(f"🔗 Xuất video: {out}\n")
        merged = merge_videos(files, out)
        if merged:
            gui_print("🎉 Xong! Video đã tạo: " + merged + "\n")
            show_video_in_gui(merged)
        else:
            gui_print("❌ Ghép video thất bại\n")

# ================== Cleanup ==================
def cleanup_temp():
    try:
        for f in os.listdir(TEMP_FOLDER):
            try:
                os.remove(os.path.join(TEMP_FOLDER, f))
            except Exception:
                pass
    except Exception as e:
        print("cleanup_temp error:", e)

# ================== Show Video in GUI (Tkinter) ==================
def show_video_in_gui(video_path):
    gui_print(f"▶ Đang chiếu: {os.path.basename(video_path)}\n")

    def run():
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        delay = 1.0 / fps if fps > 0 else 1 / 24

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # scale frame to fit label
            frame = cv2.resize(frame, (480, 360))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=img)
            # set image on label in main thread
            def update_label():
                video_label.config(image=imgtk)
                video_label.image = imgtk
            video_label.after(0, update_label)
            time.sleep(delay)
        cap.release()

    threading.Thread(target=run, daemon=True).start()

# ================== GUI ==================
root = tk.Tk()
root.title("AI Speech → Translate → Video")
root.geometry("960x720")

# Controls
btn_frame = tk.Frame(root)
btn_frame.pack(pady=6)

tk.Button(btn_frame, text="📄 Chọn Word", command=open_word_file).grid(row=0, column=0, padx=6)
tk.Button(btn_frame, text="🎬 Chọn Video", command=record_from_video).grid(row=0, column=1, padx=6)
tk.Button(btn_frame, text="▶ Nghe", bg="lightgreen", command=start_listen).grid(row=0, column=2, padx=6)
tk.Button(btn_frame, text="⛔ Dừng", bg="tomato", command=stop_listen).grid(row=0, column=3, padx=6)

# Output + video display
video_label = tk.Label(root, bg="black", width=480, height=360)
video_label.pack(pady=8)

txt_output = tk.Text(root, wrap=tk.WORD, height=12)
txt_output.pack(expand=True, fill=tk.BOTH, padx=10, pady=6)

# Start queue polling and periodic cleanup
root.after(200, process_queue)
root.after(300000, cleanup_temp)  # 5 phút auto dọn

root.mainloop()
