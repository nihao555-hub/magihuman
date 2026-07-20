"""生成 demo 成片：TTS（可复用缓存）→ 音视频对齐 → 输出 demo_final.mp4"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("COSYVOICE_DIR", "D:/CosyVoice")
os.environ.setdefault("COSYVOICE_FORCE_CPU", "1")
os.environ.setdefault("FFMPEG_BIN", "D:/humen/tools/ffmpeg/bin/ffmpeg.exe")

REF_AUDIO = r"C:\Users\EDY\Downloads\A_input_16k (2).wav"
VIDEO = r"C:\Users\EDY\Downloads\6月28日(3).mp4"
OUT_DIR = Path("D:/humen/outputs")
TTS_TEXT = "大家好，今天给大家分享一个超级实用的小技巧，看完记得点赞收藏，我们马上开始。"
PROMPT_TEXT = open(OUT_DIR / "ref_transcript.txt", encoding="utf-8").read().strip()

from extractor.av_align import align_video_to_audio, media_duration

wav = OUT_DIR / "demo_tts.wav"
final = OUT_DIR / "demo_final.mp4"

if wav.exists() and media_duration(wav) > 1:
    print("reuse TTS", wav, f"{media_duration(wav):.2f}s")
else:
    t0 = time.time()
    from extractor.tts_cosyvoice import clone_speak_cosyvoice
    clone_speak_cosyvoice(TTS_TEXT, REF_AUDIO, wav, prompt_text=PROMPT_TEXT)
    print("TTS OK", wav, f"{media_duration(wav):.2f}s", f"in {time.time()-t0:.0f}s")

t1 = time.time()
r = align_video_to_audio(VIDEO, wav, final)
print("ALIGN OK", r.strategy, f"{r.video_duration:.1f}s -> {r.audio_duration:.1f}s", f"in {time.time()-t1:.0f}s")
print("DEMO", final.resolve())
