"""单独跑 CosyVoice3 情感克隆（避免 extractor 包依赖）。"""
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "tts_cosyvoice", ROOT / "extractor" / "tts_cosyvoice.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

os.environ.setdefault("COSYVOICE_DIR", "D:/CosyVoice")
os.environ.setdefault("COSYVOICE_FORCE_CPU", "1")

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
REF = OUT / "ref_from_video.wav"
FF = Path(os.environ.get("FFMPEG_BIN", "D:/humen/tools/ffmpeg/bin/ffmpeg.exe"))
VIDEO = r"C:\Users\EDY\Downloads\6月28日(3).mp4"

if not REF.exists() or REF.stat().st_size < 1000:
    subprocess.run(
        [str(FF), "-y", "-i", VIDEO, "-t", "15", "-vn", "-ac", "1", "-ar", "16000", str(REF)],
        check=True,
        capture_output=True,
    )
    print("ref audio", REF)

trans = (OUT / "ref_transcript.txt").read_text(encoding="utf-8").strip()
text = "大家好，今天给大家分享一个超级实用的小技巧，看完记得点赞收藏，我们马上开始。"
wav = OUT / "demo_v3_tts.wav"

t0 = time.time()
mod.clone_speak_cosyvoice(
    text, REF, wav,
    ref_transcript=trans,
    fine_grained=True,
    text_frontend=False,
)
print("TTS_OK", wav, f"{time.time() - t0:.0f}s")
