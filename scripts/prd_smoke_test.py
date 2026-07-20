"""PRD 新模块冒烟测试：前置校验 / 字幕 / 封面 / 素材 / 导出 / 流水线。"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FFMPEG_BIN", "D:/humen/tools/ffmpeg/bin/ffmpeg.exe")

OUT = ROOT / "outputs"
VIDEO = ROOT / "assets" / "source_video.mp4"
TTS = OUT / "demo_v3_tts.wav"
TEXT = "大家好，今天给大家分享一个超级实用的小技巧，看完记得点赞收藏，我们马上开始。"

# 1) 前置校验
from extractor.precheck import check_reference_audio, check_source_video

audio_check = check_reference_audio(OUT / "ref_from_video.wav")
print("PRECHECK_AUDIO", json.dumps(audio_check.to_dict(), ensure_ascii=False))
video_check = check_source_video(OUT / "demo_v2_aligned.mp4", sample_frames=10)
print("PRECHECK_VIDEO", json.dumps(video_check.to_dict(), ensure_ascii=False))

# 2) 对齐一版 v3 视频供后续步骤使用
from extractor.av_align import align_video_to_audio

aligned = OUT / "demo_v3_aligned.mp4"
if not aligned.exists():
    result = align_video_to_audio(VIDEO, TTS, aligned)
    print("ALIGN", result.strategy)
else:
    print("ALIGN cached")

# 3) 字幕：比例对齐（不下载 fa-zh）→ SRT/ASS → 烧录
from extractor.subtitles import burn_subtitles, generate_subtitles

sub = generate_subtitles(
    TEXT, TTS, OUT / "subtitles", style="bold-yellow",
    keywords={"点赞收藏": "&H0000E6FF"},
    use_forced_align=False,
)
track = sub.pop("track")
print("SUBTITLES", json.dumps({k: v for k, v in sub.items()}, ensure_ascii=False))
burned = burn_subtitles(aligned, sub["ass"], OUT / "demo_v3_subtitled.mp4")
print("BURN", burned)

# 4) 封面：3 候选 × 双画幅
from extractor.cover import generate_covers

covers = generate_covers(
    aligned, "超级实用小技巧", OUT / "covers",
    subtitle="看完记得点赞收藏", aspects=["9:16", "3:4"],
)
print("COVERS", json.dumps(covers, ensure_ascii=False))

# 5) 素材：临时素材库 + 关键词映射 + 画中画合成
from extractor.materials import build_material_plan, compose_materials, MaterialHit

with tempfile.TemporaryDirectory() as tmp:
    lib = Path(tmp)
    import numpy as np, cv2

    img = np.full((400, 400, 3), (40, 160, 250), np.uint8)
    cv2.putText(img, "TIP", (110, 220), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 8)
    cv2.imwrite(str(lib / "技巧.png"), img)
    os.environ["MATERIAL_USER_DIR"] = str(lib)
    plan = build_material_plan(TEXT, track.lines)
    print("MATERIAL_PLAN", json.dumps(plan, ensure_ascii=False))
    usable = [MaterialHit(**m) for m in plan["mappings"] if m["asset"]]
    if usable:
        mat_out = compose_materials(burned, usable, OUT / "demo_v3_material.mp4")
        print("MATERIAL_VIDEO", mat_out)
        final_video = mat_out
    else:
        final_video = burned

# 6) 导出：免费版（14.16s < 15s 应通过）+ 双画幅 + 分层拦截测试
from extractor.export import TierLimitError, export_project

record = export_project(
    final_video, OUT / "export", tier="free",
    subtitle_files={"srt": sub["srt"], "ass": sub["ass"]},
    script_text=TEXT,
)
print("EXPORT_FREE", json.dumps(record["outputs"], ensure_ascii=False))

os.environ["FREE_EXPORT_MAX_SECONDS"] = "10"
try:
    export_project(final_video, OUT / "export", tier="free")
    print("TIER_GATE FAIL: 未拦截")
except TierLimitError as e:
    print("TIER_GATE OK:", e)
del os.environ["FREE_EXPORT_MAX_SECONDS"]

# 7) 流水线：原创文案入口，只跑 precheck 一步，验证状态机与断点
from extractor.pipeline import run_pipeline

with tempfile.TemporaryDirectory() as tmp:
    project = run_pipeline(
        tmp, str(OUT / "demo_v2_aligned.mp4"),
        ref_audio=str(ROOT / "assets" / "ref_voice.wav"),
        script_text=TEXT,
        tier="free",
        authorization_confirmed=True,
        max_steps=1,
    )
    summary = project.summary()
    assert summary["steps"]["precheck"]["status"] == "done", summary
    assert summary["steps"]["extracting"]["status"] == "skipped", summary
    assert summary["next_step"] == "generating_audio", summary
    print("PIPELINE", json.dumps(
        {k: v["status"] for k, v in summary["steps"].items()},
        ensure_ascii=False,
    ))

print("PRD_SMOKE_ALL_OK")
