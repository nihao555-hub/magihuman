import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("av_align", ROOT / "extractor" / "av_align.py")
av = importlib.util.module_from_spec(spec)
spec.loader.exec_module(av)

VIDEO = r"C:\Users\EDY\Downloads\6月28日(3).mp4"
OUT = ROOT / "outputs"
wav = OUT / "demo_v3_tts.wav"
aligned = OUT / "demo_v3_aligned.mp4"
r = av.align_video_to_audio(VIDEO, wav, aligned)
print("ALIGN", r.strategy, aligned)
