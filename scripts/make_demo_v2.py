"""完整成片：S2.1-Pro 克隆 → 音频优先对齐 → 第四步 V2V 对口型。"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib.util

def _load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / rel
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_env() -> None:
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_env()
_tts = _load_module("tts_fish_sota", "extractor/tts_fish_sota.py")
clone_speak_fish_sota = _tts.clone_speak_fish_sota

os.environ.setdefault("FISH_TTS_MODEL", "s2.1-pro")
os.environ.setdefault("SYNC_MODEL", "sync-3")
os.environ.setdefault("LIPSYNC_ENGINE", "auto")
os.environ.setdefault("FFMPEG_BIN", "D:/humen/tools/ffmpeg/bin/ffmpeg.exe")

VIDEO = r"C:\Users\EDY\Downloads\6月28日(3).mp4"
OUT = Path("D:/humen/outputs")
FF = Path(os.environ["FFMPEG_BIN"])
REF = OUT / "ref_from_video.wav"
TTS_TEXT = (
    "大家好！今天给大家分享一个超级实用的小技巧，"
    "[短暂停顿]看完记得点赞收藏，我们马上开始。"
)
REF_TRANSCRIPT = Path("D:/humen/outputs/ref_transcript.txt").read_text(encoding="utf-8").strip()

# 1) 从原视频提取参考音（音色更接近画面人物）
if not REF.exists() or REF.stat().st_size < 1000:
    import subprocess
    subprocess.run(
        [
            str(FF), "-y", "-i", VIDEO, "-t", "15",
            "-vn", "-ac", "1", "-ar", "16000", str(REF),
        ],
        check=True,
        capture_output=True,
    )
    print("ref audio", REF)

# 2) Fish Audio S2.1-Pro：音色克隆 + 自然语言情感控制
t0 = time.time()
_av = _load_module("av_align", "extractor/av_align.py")
align_video_to_audio = _av.align_video_to_audio
media_duration = _av.media_duration

wav = OUT / "demo_sota_tts.wav"
clone_speak_fish_sota(
    TTS_TEXT, REF, wav,
    prompt_text=REF_TRANSCRIPT,
)
print("TTS", wav, f"{media_duration(wav):.2f}s", f"in {time.time()-t0:.0f}s")

# 3) 对齐
aligned = OUT / "demo_sota_aligned.mp4"
r = align_video_to_audio(VIDEO, wav, aligned)
print("ALIGN", r.strategy, f"in {time.time()-t0:.0f}s")

# 4) 原视频 + 目标语音 → 仅重建口唇；auto 为开源 SOTA → 商业精品 → 本机草稿
final = OUT / "demo_sota_lipsync.mp4"
t1 = time.time()
from extractor.lipsync import lipsync

out, engine = lipsync(
    aligned,
    wav,
    final,
    engine=os.environ["LIPSYNC_ENGINE"],
)
print("LIPSYNC", engine, out, f"in {time.time()-t1:.0f}s")
print("FINAL", final.resolve())
