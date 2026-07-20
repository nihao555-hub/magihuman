"""音视频时长对齐（PRD 4.4 LIP-002，音频优先）。

原则：最终音轨 100% 是目标语音（LIP-011），视频画面向音频时长看齐。

策略（audio-first）：
    音频 ≤ 视频：裁掉视频尾部（trim）
    音频 > 视频（差距 ≤ tolerance 倍）：视频轻微慢放补齐（setpts，动作仍自然）
    音频 > 视频（差距更大）：拒绝合成，返回上游缩写文案或补充主题素材

输出视频恒等于音频时长，帧率保持不变（LIP-012），并合入目标音轨（原音轨剥离）。
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

# 慢放不超过 8%（超过则观感明显，改用 pingpong）
SLOWDOWN_TOLERANCE = 1.08


def _ffmpeg() -> str:
    return os.environ.get("FFMPEG_BIN", "ffmpeg")


def _ffprobe() -> str:
    ff = _ffmpeg()
    if ff.lower().endswith("ffmpeg.exe"):
        return ff[: -len("ffmpeg.exe")] + "ffprobe.exe"
    if ff.endswith("ffmpeg"):
        return ff[: -len("ffmpeg")] + "ffprobe"
    return "ffprobe"


def media_duration(path: str | Path) -> float:
    out = subprocess.run(
        [
            _ffprobe(), "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


@dataclass
class AlignResult:
    out_path: Path
    strategy: str  # trim / slowdown
    video_duration: float
    audio_duration: float

    def to_dict(self) -> dict:
        return {
            "out_path": str(self.out_path),
            "strategy": self.strategy,
            "video_duration": round(self.video_duration, 3),
            "audio_duration": round(self.audio_duration, 3),
        }


def align_video_to_audio(
    video_path: str | Path,
    audio_path: str | Path,
    out_path: str | Path,
    tolerance: float = SLOWDOWN_TOLERANCE,
) -> AlignResult:
    """输出：画面与 audio 等长、音轨为 audio 的 mp4（原音轨剥离）。"""
    video_path = Path(video_path).absolute()
    audio_path = Path(audio_path).absolute()
    out_path = Path(out_path).absolute()
    for p in (video_path, audio_path):
        if not p.exists():
            raise FileNotFoundError(f"输入不存在: {p}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vd = media_duration(video_path)
    ad = media_duration(audio_path)
    common = [
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:a", "aac", "-b:a", "192k",
        "-t", f"{ad:.3f}",
        "-y", str(out_path),
    ]

    if ad <= vd:
        # 音频短：裁视频尾部，画面无需重编码处理速度
        strategy = "trim"
        cmd = [
            _ffmpeg(), "-v", "error",
            "-i", str(video_path), "-i", str(audio_path),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            *common,
        ]
    elif ad <= vd * tolerance:
        # 音频略长：视频整体慢放到与音频等长
        strategy = "slowdown"
        factor = ad / vd
        cmd = [
            _ffmpeg(), "-v", "error",
            "-i", str(video_path), "-i", str(audio_path),
            "-filter_complex", f"[0:v]setpts={factor:.6f}*PTS[v]",
            "-map", "[v]", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{ad:.3f}",
            "-y", str(out_path),
        ]
    else:
        raise RuntimeError(
            "目标音频明显长于原视频："
            f"{ad:.1f}s > {vd:.1f}s（允许上限 {vd * tolerance:.1f}s）。"
            "请缩写文案，或通过主题素材/B-roll扩充画面；"
            "已禁用会造成动作倒放的 pingpong。"
        )

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 对齐失败({strategy}): {proc.stderr[-1500:]}")
    return AlignResult(out_path, strategy, vd, ad)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="音视频时长对齐（音频优先）")
    parser.add_argument("video")
    parser.add_argument("audio")
    parser.add_argument("out")
    args = parser.parse_args(argv)
    result = align_video_to_audio(args.video, args.audio, args.out)
    print(json.dumps(result.to_dict(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
