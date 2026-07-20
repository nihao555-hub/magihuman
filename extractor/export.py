"""视频导出（PRD 4.9，EXP-001~008：双画幅 + 时长分层 + 质检 + 交付包）。

默认规格：9:16 → 1080×1920；3:4 → 1080×1440（人脸安全区优先裁切）；
H.264 + AAC 44.1kHz，MP4；免费版 ≤15s，高级版 1 分钟以上（开关可配）。
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

FREE_MAX_SECONDS = 15.0
ASPECT_SPECS = {
    "9:16": (1080, 1920),
    "3:4": (1080, 1440),
}


def _ffmpeg() -> str:
    return os.environ.get("FFMPEG_BIN", "ffmpeg")


def _ffprobe() -> str:
    ff = _ffmpeg()
    name = Path(ff).name.lower()
    if name in ("ffmpeg", "ffmpeg.exe"):
        return str(Path(ff).with_name("ffprobe" + (".exe" if name.endswith(".exe") else "")))
    return "ffprobe"


def _probe(path: Path) -> dict:
    proc = subprocess.run(
        [
            _ffprobe(), "-v", "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,avg_frame_rate:format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return json.loads(proc.stdout)


class TierLimitError(Exception):
    """免费版额度限制（EXP-008）：给升级引导而非报错堆栈。"""


@dataclass
class QcIssue:
    key: str
    level: str  # warn | block
    message: str


def quality_check(video_path: Path) -> list[QcIssue]:
    """EXP-001 最终质检：黑帧、静音、音画时长差。"""
    issues: list[QcIssue] = []
    info = _probe(video_path)
    streams = info.get("streams", [])
    video = next((s for s in streams if s["codec_type"] == "video"), None)
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    if video is None:
        return [QcIssue("video", "block", "文件缺少视频流")]
    if audio is None:
        issues.append(QcIssue("audio", "block", "文件缺少音频流"))

    proc = subprocess.run(
        [
            _ffmpeg(), "-v", "info", "-i", str(video_path),
            "-vf", "blackdetect=d=0.5:pix_th=0.10",
            "-af", "silencedetect=n=-45dB:d=1.0",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, timeout=600,
    )
    log = proc.stderr or ""
    if "blackdetect" in log and "black_start" in log:
        issues.append(QcIssue("black", "warn", "检测到疑似黑帧片段，请预览确认"))
    if "silence_start" in log:
        issues.append(QcIssue("silence", "warn", "检测到 ≥1s 静音片段，请确认是否符合预期"))

    # 音画时长差
    proc2 = subprocess.run(
        [
            _ffprobe(), "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
        ],
        capture_output=True, text=True, timeout=30,
    )
    try:
        audio_duration = float(proc2.stdout.strip())
        total = float(info["format"]["duration"])
        if abs(total - audio_duration) > 0.25:
            issues.append(
                QcIssue("av-sync", "warn",
                        f"音画时长差 {abs(total - audio_duration):.2f}s")
            )
    except (ValueError, KeyError):
        pass
    return issues


def _face_center_x(video_path: Path) -> float:
    """3:4 裁切前定位人脸水平中心（0~1），失败取 0.5（EXP-007 不切人脸）。"""
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        centers = []
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for idx in range(0, total, max(1, total // 8)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.1, 5)
            if len(faces):
                x, _, w, _ = max(faces, key=lambda f: f[2] * f[3])
                centers.append((x + w / 2) / gray.shape[1])
        cap.release()
        if centers:
            return float(sum(centers) / len(centers))
    except Exception:
        pass
    return 0.5


def render_aspect(
    source: Path,
    out_path: Path,
    aspect: str,
    watermark_text: str | None = None,
) -> Path:
    """按目标画幅缩放/裁切（3:4 人脸安全区优先），标准化编码。"""
    width, height = ASPECT_SPECS[aspect]
    info = _probe(source)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    src_w, src_h = int(video["width"]), int(video["height"])

    src_ratio = src_w / src_h
    dst_ratio = width / height
    if abs(src_ratio - dst_ratio) < 1e-3:
        vf = f"scale={width}:{height}"
    elif src_ratio < dst_ratio:
        # 源更窄 → 按宽缩放后裁上下
        vf = (
            f"scale={width}:-2,"
            f"crop={width}:{height}:0:(ih-{height})/3"
        )
    else:
        # 源更宽 → 人脸中心水平裁切
        center = _face_center_x(source)
        vf = (
            f"scale=-2:{height},"
            f"crop={width}:{height}:"
            f"min(max(iw*{center:.4f}-{width}/2\\,0)\\,iw-{width}):0"
        )
    if watermark_text:
        safe = watermark_text.replace("'", "").replace(":", r"\:")
        vf += (
            f",drawtext=text='{safe}':fontcolor=white@0.55:fontsize=30:"
            f"x=w-tw-30:y=40:shadowcolor=black@0.5:shadowx=2:shadowy=2"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            _ffmpeg(), "-v", "error", "-y", "-i", str(source),
            "-vf", vf,
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
            "-movflags", "+faststart",
            "-metadata", "comment=AI-generated content (Human IP Studio)",
            str(out_path),
        ],
        capture_output=True, text=True, timeout=3600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"导出失败({aspect}): {proc.stderr[-1500:]}")
    return out_path


def export_project(
    video_path: str | Path,
    out_dir: str | Path,
    tier: str = "free",                      # free | premium（EXP-008）
    aspects: list[str] | None = None,        # 默认 9:16 + 3:4（EXP-007）
    subtitle_files: dict[str, str] | None = None,
    cover_files: list[str] | None = None,
    script_text: str | None = None,
    watermark_text: str | None = None,
    history_file: str | Path | None = None,
) -> dict:
    """产出双画幅 MP4 + 字幕 + 文案 + 封面 + 导出记录（EXP-002/003/004/006）。"""
    video_path = Path(video_path).absolute()
    out_dir = Path(out_dir).absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    aspects = aspects or ["9:16", "3:4"]

    duration = float(_probe(video_path)["format"]["duration"])
    max_seconds = float(
        os.environ.get("FREE_EXPORT_MAX_SECONDS", FREE_MAX_SECONDS)
    )
    if tier == "free" and duration > max_seconds:
        raise TierLimitError(
            f"免费版最长导出 {max_seconds:.0f} 秒（当前 {duration:.1f} 秒）。"
            "升级高级版即可导出 1 分钟以上完整视频。"
        )

    issues = quality_check(video_path)
    if any(i.level == "block" for i in issues):
        raise RuntimeError(
            "最终质检未通过: "
            + "; ".join(i.message for i in issues if i.level == "block")
        )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    outputs: dict[str, str] = {}
    for aspect in aspects:
        suffix = aspect.replace(":", "x")
        outputs[aspect] = str(
            render_aspect(
                video_path,
                out_dir / f"final_{suffix}_{stamp}.mp4",
                aspect,
                watermark_text=watermark_text,
            )
        )
    if script_text:
        script_file = out_dir / f"script_{stamp}.txt"
        script_file.write_text(script_text, encoding="utf-8")
        outputs["script"] = str(script_file)
    for key, path in (subtitle_files or {}).items():
        if path and Path(path).exists():
            outputs[f"subtitle_{key}"] = path
    if cover_files:
        outputs["covers"] = json.dumps(cover_files, ensure_ascii=False)

    record = {
        "time": stamp,
        "tier": tier,
        "duration": round(duration, 2),
        "aspects": aspects,
        "outputs": outputs,
        "qc": [i.__dict__ for i in issues],
    }
    history_path = Path(history_file or out_dir / "export_history.json")
    history: list = []
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except ValueError:
            history = []
    history.append(record)
    history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    record["history_file"] = str(history_path)
    return record
