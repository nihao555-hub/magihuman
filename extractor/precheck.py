"""上传素材前置校验（PRD 4.5 / 7.1，PRE-001~005、LIP-001、AUD-006）。

在开始生成前拦截会导致效果差的素材：
    视频：损坏、无人脸/人脸过小（远景）、嘴部遮挡无法评估、镜头晃动、分辨率过低
    音频：静音、削波、音量过低、信噪比过低（嘈杂）、时长异常、单调（数数式）

每项返回 pass / warn / block 三种状态（PRE-005），block 项阻止进入生成。
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MIN_FACE_RATIO = 0.04       # 人脸高度占画面高度比例低于此值视为远景（PRE-003）
SHAKE_WARN_THRESHOLD = 12.0  # 平均帧间位移（像素）超过此值提示晃动（PRE-002）
SNR_WARN_DB = 12.0          # 信噪比低于此值提示嘈杂（PRE-001）
CLIP_RATIO_BLOCK = 0.01     # 削波采样占比
MIN_RES_HEIGHT = 720        # PRD：最低 720P


@dataclass
class CheckItem:
    key: str
    level: str    # pass | warn | block
    message: str


@dataclass
class PrecheckResult:
    items: list[CheckItem] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(i.level == "block" for i in self.items)

    def add(self, key: str, level: str, message: str) -> None:
        self.items.append(CheckItem(key, level, message))

    def to_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "items": [i.__dict__ for i in self.items],
        }


def _ffmpeg() -> str:
    return os.environ.get("FFMPEG_BIN", "ffmpeg")


def _ffprobe() -> str:
    ff = _ffmpeg()
    name = Path(ff).name.lower()
    if name in ("ffmpeg", "ffmpeg.exe"):
        return str(Path(ff).with_name("ffprobe" + (".exe" if name.endswith(".exe") else "")))
    return "ffprobe"


def _probe(path: Path) -> dict | None:
    try:
        proc = subprocess.run(
            [
                _ffprobe(), "-v", "error",
                "-show_entries",
                "stream=codec_type,width,height,avg_frame_rate:format=duration",
                "-of", "json", str(path),
            ],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _load_audio_mono(path: Path, sr: int = 16000) -> np.ndarray | None:
    """用 ffmpeg 解码为 16k 单声道 float32。"""
    try:
        proc = subprocess.run(
            [
                _ffmpeg(), "-v", "error", "-i", str(path),
                "-f", "f32le", "-ac", "1", "-ar", str(sr), "-",
            ],
            capture_output=True, timeout=120,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        return np.frombuffer(proc.stdout, dtype=np.float32)
    except (OSError, subprocess.SubprocessError):
        return None


def _estimate_snr_db(samples: np.ndarray, sr: int = 16000) -> float:
    """帧能量法估计信噪比：低能量帧视为噪声底，高能量帧视为语音。"""
    frame = sr // 50  # 20ms
    n = len(samples) // frame
    if n < 10:
        return 99.0
    energies = np.array([
        float(np.sqrt(np.mean(samples[i * frame:(i + 1) * frame] ** 2)) + 1e-9)
        for i in range(n)
    ])
    noise = np.percentile(energies, 10)
    speech = np.percentile(energies, 90)
    return float(20 * np.log10(speech / noise))


def check_reference_audio(path: str | Path) -> PrecheckResult:
    """参考音/音频质量预检（PRE-001、PRE-004、AUD-006）。"""
    result = PrecheckResult()
    path = Path(path)
    if not path.exists():
        result.add("exists", "block", f"文件不存在: {path}")
        return result

    samples = _load_audio_mono(path)
    if samples is None or len(samples) == 0:
        result.add("decode", "block", "音频无法解码，文件可能损坏")
        return result

    duration = len(samples) / 16000
    if duration < 3:
        result.add("duration", "block", f"音频过短（{duration:.1f}s），建议 10-30 秒自然说话")
    elif duration < 5:
        result.add("duration", "warn", f"音频较短（{duration:.1f}s），克隆相似度可能下降")
    elif duration > 60:
        result.add("duration", "warn", f"音频较长（{duration:.1f}s），将只取前 30 秒")
    else:
        result.add("duration", "pass", f"时长 {duration:.1f}s")

    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples ** 2)))
    if peak < 0.005 or rms < 0.001:
        result.add("volume", "block", "音频近乎静音，请检查录音")
    elif rms < 0.01:
        result.add("volume", "warn", "音量偏低，建议增益或重录")
    else:
        result.add("volume", "pass", "音量正常")

    clip_ratio = float(np.mean(np.abs(samples) > 0.985))
    if clip_ratio > CLIP_RATIO_BLOCK:
        result.add("clipping", "block", f"存在明显削波（{clip_ratio:.1%} 采样爆音），请重录")
    elif clip_ratio > 0.001:
        result.add("clipping", "warn", "轻微削波，可能影响克隆音质")
    else:
        result.add("clipping", "pass", "无削波")

    # PRE-001 为提示性校验：嘈杂给 warn（可强制继续），不直接 block
    snr = _estimate_snr_db(samples)
    if snr < 6:
        result.add(
            "noise", "warn",
            f"环境嘈杂（SNR≈{snr:.0f}dB），克隆音色会带底噪/机械感，强烈建议换安静素材或先降噪",
        )
    elif snr < SNR_WARN_DB:
        result.add("noise", "warn", f"有底噪（SNR≈{snr:.0f}dB），建议先降噪")
    else:
        result.add("noise", "pass", f"底噪可接受（SNR≈{snr:.0f}dB）")

    # 单调检测（数数式）：语音帧能量方差过小 → 提示（PRE-004）
    frame = 16000 // 50
    n = len(samples) // frame
    if n >= 50:
        energies = np.array([
            float(np.sqrt(np.mean(samples[i * frame:(i + 1) * frame] ** 2)))
            for i in range(n)
        ])
        active = energies[energies > np.percentile(energies, 30)]
        variation = float(np.std(active) / (np.mean(active) + 1e-9))
        if variation < 0.25:
            result.add(
                "monotone", "warn",
                "样本语调平坦（疑似数数/朗读式），建议换自然说话片段",
            )
        else:
            result.add("monotone", "pass", "语调自然")
    return result


def check_source_video(path: str | Path, sample_frames: int = 24) -> PrecheckResult:
    """原视频预检（LIP-001、PRE-002、PRE-003）。"""
    import cv2

    result = PrecheckResult()
    path = Path(path)
    if not path.exists():
        result.add("exists", "block", f"文件不存在: {path}")
        return result

    info = _probe(path)
    if info is None:
        result.add("decode", "block", "视频无法解析，文件可能损坏")
        return result
    video_stream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        result.add("decode", "block", "文件中没有视频流")
        return result
    height = int(video_stream.get("height") or 0)
    if height < MIN_RES_HEIGHT:
        result.add("resolution", "warn", f"分辨率偏低（{height}p），推荐 1080P、最低 720P")
    else:
        result.add("resolution", "pass", f"分辨率 {height}p")
    duration = float((info.get("format") or {}).get("duration") or 0)
    if duration > 180:
        result.add("length", "warn", f"视频 {duration:.0f}s，超过单条 3 分钟建议，将分段处理")
    else:
        result.add("length", "pass", f"时长 {duration:.0f}s")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        result.add("open", "block", "视频无法打开")
        return result
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // sample_frames)
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    face_ratios: list[float] = []
    face_hits = 0
    sampled = 0
    prev_gray = None
    shifts: list[float] = []
    for idx in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        sampled += 1
        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(24, 24))
        if len(faces):
            face_hits += 1
            h = max(fh for (_, _, _, fh) in faces)
            face_ratios.append(h / gray.shape[0])
        if prev_gray is not None:
            shift, _ = cv2.phaseCorrelate(
                np.float32(prev_gray), np.float32(gray)
            )
            shifts.append(float(np.hypot(*shift)) * 2)  # 还原到原尺度
        prev_gray = gray
    cap.release()

    if sampled == 0:
        result.add("frames", "block", "无法读取视频帧")
        return result
    hit_rate = face_hits / sampled
    if hit_rate < 0.3:
        result.add(
            "face", "block",
            "大部分画面检测不到人脸（远景或侧脸过多），请换近景正脸素材",
        )
    elif hit_rate < 0.7:
        result.add("face", "warn", f"仅 {hit_rate:.0%} 采样帧检测到人脸，效果可能不稳")
    else:
        result.add("face", "pass", f"{hit_rate:.0%} 采样帧检测到人脸")
    if face_ratios:
        median_ratio = float(np.median(face_ratios))
        if median_ratio < MIN_FACE_RATIO:
            result.add(
                "face_size", "block",
                f"人脸占比过小（{median_ratio:.1%}），嘴部识别不到，请换近景素材",
            )
        elif median_ratio < MIN_FACE_RATIO * 2:
            result.add("face_size", "warn", f"人脸偏小（{median_ratio:.1%}），建议靠近镜头")
        else:
            result.add("face_size", "pass", f"人脸占比 {median_ratio:.1%}")

    if shifts:
        avg_shift = float(np.mean(shifts))
        if avg_shift > SHAKE_WARN_THRESHOLD:
            result.add(
                "shake", "warn",
                f"镜头晃动明显（平均位移 {avg_shift:.1f}px），可能影响口型贴合",
            )
        else:
            result.add("shake", "pass", "镜头稳定")

    # 声音嘈杂检测（对带音轨的视频，PRE-001）
    has_audio = any(
        s.get("codec_type") == "audio" for s in info.get("streams", [])
    )
    if has_audio:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            proc = subprocess.run(
                [
                    _ffmpeg(), "-v", "error", "-y", "-i", str(path),
                    "-t", "30", "-vn", "-ac", "1", "-ar", "16000", str(wav),
                ],
                capture_output=True, timeout=120,
            )
            if proc.returncode == 0 and wav.exists():
                samples = _load_audio_mono(wav)
                if samples is not None and len(samples):
                    snr = _estimate_snr_db(samples)
                    if snr < SNR_WARN_DB:
                        result.add(
                            "audio_noise", "warn",
                            f"原视频环境嘈杂（SNR≈{snr:.0f}dB），建议换安静素材或仅用画面",
                        )
                    else:
                        result.add("audio_noise", "pass", "原视频音轨底噪可接受")
    return result


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="上传素材前置校验")
    parser.add_argument("path")
    parser.add_argument("--kind", choices=["video", "audio"], default="video")
    args = parser.parse_args()
    result = (
        check_source_video(args.path)
        if args.kind == "video"
        else check_reference_audio(args.path)
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 1 if result.blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
