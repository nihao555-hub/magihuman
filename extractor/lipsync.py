"""原视频第四步对口型路由。

open-sota：LipForcing 14B，输入原视频+目标语音，默认只替换嘴部区域。
quality：Sync Labs sync-3 商业精品模式。
draft：MuseTalk 1.5 本机快速草稿；LatentSync 仅保留兼容。
"""

from __future__ import annotations

import os
from pathlib import Path


def lipsync(
    video_path: str | Path,
    audio_path: str | Path,
    out_path: str | Path,
    engine: str | None = None,
    version: str = "v15",
    bbox_shift: int = 0,
    inference_steps: int = 20,
    guidance_scale: float = 1.5,
    ffmpeg_path: str = "/usr/bin",
    timeout: int = 7200,
) -> tuple[Path, str]:
    """返回 (输出路径, 实际引擎名)。"""
    engine = (engine or os.environ.get("LIPSYNC_ENGINE", "auto")).lower()

    if engine == "auto":
        from .lipsync_lipforcing import lipforcing_available
        from .lipsync_latentsync import latentsync_available
        from .lipsync_sync3 import sync3_available

        if lipforcing_available():
            engine = "lipforcing"
        elif sync3_available():
            engine = "sync3"
        elif latentsync_available():
            engine = "latentsync"
        else:
            engine = "musetalk"

    if engine in ("lipforcing", "lipforcing-14b", "open", "open-sota"):
        from .lipsync_lipforcing import lipsync_lipforcing

        out = lipsync_lipforcing(
            video_path,
            audio_path,
            out_path,
            timeout=timeout,
        )
        backend = (
            "remote"
            if os.environ.get("LIPFORCING_API_URL")
            else "local-48gb"
        )
        return out, f"lipforcing-14b({backend})"

    if engine in ("sync3", "sync-3", "sync", "quality", "commercial"):
        from .lipsync_sync3 import lipsync_sync3

        out = lipsync_sync3(
            video_path,
            audio_path,
            out_path,
            timeout=timeout,
        )
        return out, "sync-3"

    if engine in ("latentsync", "latentsync-1.6", "ls"):
        from .lipsync_latentsync import lipsync_latentsync

        # 旧 API 的 v15 映射到 LatentSync 1.6；显式 1.5 走轻量版
        if version in ("1.5", "v1.5"):
            ls_ver = "1.5"
        else:
            ls_ver = "1.6"
        out = lipsync_latentsync(
            video_path,
            audio_path,
            out_path,
            version=ls_ver,
            inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            timeout=timeout,
        )
        backend = (
            "remote-ssh"
            if os.environ.get("LATENTSYNC_REMOTE", "").lower()
            in ("1", "true", "yes", "on")
            else "local"
        )
        return out, f"latentsync-{ls_ver}({backend})"

    if engine in ("musetalk", "muse", "draft", "local-draft"):
        from .lipsync_musetalk import lipsync_musetalk

        out = lipsync_musetalk(
            video_path,
            audio_path,
            out_path,
            version=version if version in ("v15", "v1") else "v15",
            bbox_shift=bbox_shift,
            ffmpeg_path=ffmpeg_path,
            timeout=timeout,
        )
        return out, f"musetalk-{version}"

    if engine == "moark":
        raise RuntimeError(
            "模力方舟 Serverless 暂无对口型/口型同步模型"
            "（仅有 Wan/Hunyuan 等文生视频）。请使用本地 latentsync。"
        )

    raise ValueError(
        f"未知 lipsync 引擎: {engine}。可选: auto | lipforcing | sync3 "
        "| musetalk | latentsync"
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="原视频对口型（开源 LipForcing → 商业 Sync-3 → 本机草稿）"
    )
    parser.add_argument("video", help="含人脸的原视频")
    parser.add_argument("audio", help="驱动音频（配音）")
    parser.add_argument("out", help="输出 mp4 路径")
    parser.add_argument(
        "--engine",
        default=os.environ.get("LIPSYNC_ENGINE", "auto"),
        choices=[
            "auto",
            "lipforcing",
            "sync3",
            "musetalk",
            "latentsync",
        ],
    )
    parser.add_argument(
        "--version",
        default="14b",
        help="LipForcing: 14b；Sync: sync-3；LatentSync: 1.6/1.5",
    )
    parser.add_argument("--bbox-shift", type=int, default=0)
    parser.add_argument("--inference-steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    args = parser.parse_args(argv)

    out, used = lipsync(
        args.video,
        args.audio,
        args.out,
        engine=args.engine,
        version=args.version,
        bbox_shift=args.bbox_shift,
        inference_steps=args.inference_steps,
        guidance_scale=args.guidance_scale,
    )
    print(f"{out}\tengine={used}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
