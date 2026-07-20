"""完整实跑：IndexTTS-2 → 远端 LatentSync 1.6 → 字幕/素材/封面 → 双画幅导出。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_TEXT = (
    "大家好，今天给大家分享一个超级实用的小技巧，"
    "看完记得点赞收藏，我们马上开始。"
)


def _load_env() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video", default=str(ROOT / "assets" / "source_video.mp4")
    )
    parser.add_argument(
        "--ref-audio", default=str(ROOT / "assets" / "ref_voice.wav")
    )
    parser.add_argument(
        "--from-source", action="store_true",
        help="从源视频音轨转写开始，执行提取和改写，不使用现成测试文案",
    )
    parser.add_argument(
        "--content-link",
        help="把社媒链接音轨作为转写/改写内容源，画面仍使用 --video",
    )
    parser.add_argument(
        "--content-max-seconds",
        type=float,
        help="只取链接音轨开头指定秒数，便于与目标画面时长匹配",
    )
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--text-file", help="UTF-8 文案文件，适合一分钟以上长文案")
    parser.add_argument("--cover-title")
    parser.add_argument(
        "--material-keywords",
        help="逗号分隔的具体主题词；不填则从完整文案提取",
    )
    parser.add_argument(
        "--max-ai-materials", type=int,
        help="最多生成多少条 AI 素材；默认按文案长度自动取 1–6 条",
    )
    parser.add_argument("--project-dir")
    parser.add_argument("--no-ai-material", action="store_true")
    parser.add_argument(
        "--ai-cover", action="store_true",
        help="允许生成式图片重绘；默认关闭以保留真实人物首帧",
    )
    parser.add_argument("--no-ai-cover", action="store_true")
    parser.add_argument(
        "--rerun-export", action="store_true",
        help="保留上游产物，仅把导出步骤标记为需要重跑",
    )
    parser.add_argument(
        "--rerun-from",
        choices=[
            "precheck", "extracting", "rewriting", "generating_audio",
            "lipsyncing", "subtitling", "matching_material",
            "generating_cover", "exporting",
        ],
        help="从指定步骤重跑，并自动刷新下游产物",
    )
    args = parser.parse_args()

    _load_env()
    os.environ.setdefault(
        "FFMPEG_BIN", str(ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe")
    )
    os.environ["TTS_ENGINE"] = "indextts"
    os.environ["LIPSYNC_ENGINE"] = "latentsync"
    os.environ["LATENTSYNC_VERSION"] = "1.6"
    os.environ["SUBTITLE_REQUIRE_FORCED_ALIGN"] = "1"
    os.environ["REMOTE_AI"] = "1"
    from_source = args.from_source or bool(args.content_link)
    if from_source:
        os.environ["LOCAL_REWRITE_REQUIRED"] = "1"

    stamp = time.strftime("%Y%m%d_%H%M%S")
    project_dir = Path(
        args.project_dir
        or ROOT / "outputs" / (
            f"full_source_pipeline_{stamp}"
            if from_source
            else f"full_pipeline_{stamp}"
        )
    ).absolute()
    text = None if from_source else (
        Path(args.text_file).read_text(encoding="utf-8").strip()
        if args.text_file else args.text
    )
    if not from_source and not text:
        raise ValueError("文案不能为空")
    material_keywords = (
        [word.strip() for word in args.material_keywords.split(",") if word.strip()]
        if args.material_keywords
        else (["小技巧"] if text == DEFAULT_TEXT else None)
    )
    max_ai_materials = args.max_ai_materials or min(
        6, max(1, (len(text) // 100) if text else 4)
    )

    from extractor.pipeline import Project, run_pipeline

    link_result = None
    transcript_audio = None
    if args.content_link:
        from extractor.downloader import download_audio

        link_result = download_audio(
            args.content_link, project_dir / "source_download"
        )
        transcript_audio = link_result.audio_path
        if args.content_max_seconds:
            transcript_audio = (
                project_dir / "source_download"
                / f"content_first_{args.content_max_seconds:g}s.wav"
            )
            proc = subprocess.run(
                [
                    os.environ["FFMPEG_BIN"],
                    "-v", "error", "-y",
                    "-i", str(link_result.audio_path),
                    "-t", str(args.content_max_seconds),
                    "-vn", "-ac", "1", "-ar", "16000",
                    str(transcript_audio),
                ],
                capture_output=True,
                text=True,
                timeout=1800,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"链接音轨裁切失败: {proc.stderr[-1500:]}"
                )

    rerun_from = args.rerun_from or ("exporting" if args.rerun_export else None)
    if rerun_from:
        existing = Project.load(project_dir)
        existing.step(rerun_from).status = "stale"
        existing.mark_downstream_stale(rerun_from)
        existing.save()

    project = run_pipeline(
        project_dir,
        source_video=str(Path(args.video).absolute()),
        ref_audio=str(Path(args.ref_audio).absolute()),
        script_text=text,
        tts_text=text,
        tier="premium",
        entry="link" if from_source else "own-script",
        authorization_confirmed=True,
        inputs={
            "subtitle_style": "karaoke-pop",
            "subtitle_keywords": (
                None if from_source else {
                    "小技巧": "&H0000E6FF",
                    "点赞收藏": "&H0000FF00",
                }
            ),
            "karaoke": True,
            "material_keywords": material_keywords,
            "material_context": text,
            "ai_material_fallback": not args.no_ai_material,
            "max_ai_materials": max_ai_materials,
            "cover_title": (
                args.cover_title
                or (None if from_source else "超级实用小技巧")
            ),
            "ai_cover": args.ai_cover and not args.no_ai_cover,
            "cover_first_frame": True,
            "transcript_audio": (
                str(transcript_audio) if transcript_audio else None
            ),
            "source_link": link_result.webpage_url if link_result else None,
            "source_title": link_result.title if link_result else None,
            "rewrite_instruction": (
                "保留全部事实、数字、核心观点和大致时长，去掉口头禅，"
                "改成自然、有节奏、适合抖音真人口播的中文，不要新增事实"
            ),
        },
    )
    summary = project.summary()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"PROJECT_DIR={project_dir}")
    failed = [
        name
        for name, step in summary["steps"].items()
        if step["status"] == "failed"
    ]
    return 1 if failed or summary["state"] != "ready" else 0


if __name__ == "__main__":
    raise SystemExit(main())
