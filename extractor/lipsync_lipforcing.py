"""LipForcing 14B 开源 V2V 口型同步适配器。

第四步输入为“原视频 + 目标语音”，默认只融合生成的嘴部区域，人物身份、背景、
构图和其余动作保持原视频。官方 14B 权重约需 37GB 显存，因此本机 6GB GPU
使用远程开源 GPU Worker；具备 48GB GPU 时也可直接本地子进程推理。
"""

from __future__ import annotations

import json
import math
import mimetypes
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urljoin

import requests

_DEFAULT_DIR = "D:/LipForcing" if os.name == "nt" else os.path.expanduser("~/LipForcing")
_TERMINAL = {"COMPLETED", "FAILED", "REJECTED"}
_MIN_VRAM_GB = 36.0
_MODEL_FPS = 25.0
_CHUNK_SIZE = 3


def _ffmpeg() -> str:
    return os.environ.get("FFMPEG_BIN", "ffmpeg")


def _ffprobe() -> str:
    ffmpeg = _ffmpeg()
    name = Path(ffmpeg).name.lower()
    if name in ("ffmpeg", "ffmpeg.exe"):
        suffix = ".exe" if name.endswith(".exe") else ""
        return str(Path(ffmpeg).with_name(f"ffprobe{suffix}"))
    return "ffprobe"


def _run_checked(command: list[str], timeout: int = 600) -> None:
    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"命令执行失败(exit={proc.returncode}): {detail[-2000:]}")


def _duration(path: Path) -> float:
    proc = subprocess.run(
        [
            _ffprobe(),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(json.loads(proc.stdout)["format"]["duration"])


def _video_fps(path: Path) -> float:
    proc = subprocess.run(
        [
            _ffprobe(),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rate = json.loads(proc.stdout)["streams"][0]["avg_frame_rate"]
    numerator, denominator = rate.split("/", 1)
    fps = float(numerator) / float(denominator)
    return fps if fps > 0 else _MODEL_FPS


def _num_latent_frames(audio_duration: float) -> int:
    """向上取整到 AR chunk，确保模型视频不短于目标音频。"""
    target_frames = max(1, math.ceil(audio_duration * _MODEL_FPS))
    latent_frames = math.ceil((target_frames - 1) / 4) + 1
    return math.ceil(latent_frames / _CHUNK_SIZE) * _CHUNK_SIZE


def _prepare_video(source: Path, prepared: Path) -> None:
    """模型按 25fps 训练，先转换帧率以免原动作被错误慢放。"""
    _run_checked(
        [
            _ffmpeg(),
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-an",
            "-vf",
            f"fps={_MODEL_FPS:g}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(prepared),
        ]
    )


def _finalize_video(
    generated: Path,
    audio: Path,
    out: Path,
    source_fps: float,
    audio_duration: float,
) -> None:
    """恢复源帧率，并强制最终音轨和时长完全以目标音频为准。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    _run_checked(
        [
            _ffmpeg(),
            "-v",
            "error",
            "-y",
            "-i",
            str(generated),
            "-i",
            str(audio),
            "-filter:v",
            f"fps={source_fps:.6f},tpad=stop_mode=clone:stop_duration=1",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{audio_duration:.6f}",
            str(out),
        ]
    )


def _gpu_vram_gb() -> float | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return max(float(line.strip()) for line in proc.stdout.splitlines()) / 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _python(repo: Path) -> str:
    configured = os.environ.get("LIPFORCING_PYTHON")
    if configured:
        return configured
    for rel in (".venv/bin/python", ".venv/Scripts/python.exe"):
        candidate = repo / rel
        if candidate.exists():
            return str(candidate)
    raise RuntimeError(
        "未找到 LipForcing Python 环境；请配置 LIPFORCING_PYTHON。"
    )


def _weight_paths(repo: Path) -> dict[str, Path]:
    root = Path(os.environ.get("LIPFORCING_WEIGHTS", repo / "weights"))
    return {
        "ckpt": Path(
            os.environ.get("LIPFORCING_CKPT", root / "lipforcing_14b.pth")
        ),
        "vae": Path(
            os.environ.get(
                "LIPFORCING_VAE",
                root / "Wan2.1-T2V-14B" / "Wan2.1_VAE.pth",
            )
        ),
        "wav2vec": Path(
            os.environ.get(
                "LIPFORCING_WAV2VEC",
                root / "wav2vec2-base-960h",
            )
        ),
        "mask": Path(os.environ.get("LIPFORCING_MASK", root / "mask.png")),
        "taehv": Path(os.environ.get("LIPFORCING_TAEHV", root / "taew2_1.pth")),
    }


def lipforcing_local_available() -> bool:
    repo = Path(os.environ.get("LIPFORCING_DIR", _DEFAULT_DIR))
    if not repo.is_dir() or (_gpu_vram_gb() or 0) < _MIN_VRAM_GB:
        return False
    try:
        _python(repo)
    except RuntimeError:
        return False
    paths = _weight_paths(repo)
    text_embeds = os.environ.get("LIPFORCING_TEXT_EMBEDS")
    text_encoder = os.environ.get("LIPFORCING_TEXT_ENCODER")
    return all(path.exists() for path in paths.values()) and bool(
        (text_embeds and Path(text_embeds).exists())
        or (text_encoder and Path(text_encoder).exists())
    )


def lipforcing_remote_available() -> bool:
    configured = os.environ.get("LIPFORCING_API_URL")
    if not configured:
        return False
    if os.environ.get("LIPFORCING_SKIP_HEALTH_CHECK", "").lower() in (
        "1",
        "true",
        "yes",
    ):
        return True
    try:
        response = requests.get(
            urljoin(configured.rstrip("/") + "/", "healthz"),
            timeout=3,
        )
        return response.status_code == 200 and response.json().get("status") == "ok"
    except (requests.RequestException, ValueError):
        return False


def lipforcing_available() -> bool:
    return lipforcing_remote_available() or lipforcing_local_available()


def _local_inference(
    video: Path,
    audio: Path,
    raw_out: Path,
    num_latent_frames: int,
    timeout: int,
) -> None:
    repo = Path(os.environ.get("LIPFORCING_DIR", _DEFAULT_DIR))
    vram = _gpu_vram_gb() or 0
    if vram < _MIN_VRAM_GB and os.environ.get(
        "LIPFORCING_ALLOW_LOW_VRAM", ""
    ).lower() not in ("1", "true", "yes"):
        raise RuntimeError(
            f"LipForcing 14B 约需 37GB 显存，当前检测到 {vram:.1f}GB；"
            "请配置 LIPFORCING_API_URL 使用 48GB 远程 GPU Worker。"
        )

    paths = _weight_paths(repo)
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"LipForcing 权重不完整: {missing}")

    command = [
        _python(repo),
        "scripts/inference/inference_streaming.py",
        "--ckpt_path",
        str(paths["ckpt"]),
        "--vae_path",
        str(paths["vae"]),
        "--wav2vec_path",
        str(paths["wav2vec"]),
        "--mask_path",
        str(paths["mask"]),
        "--taehv_ckpt",
        str(paths["taehv"]),
        "--video_path",
        str(video),
        "--audio_path",
        str(audio),
        "--output_path",
        str(raw_out),
        "--num_latent_frames",
        str(num_latent_frames),
        "--fps",
        f"{_MODEL_FPS:g}",
        "--local_attn_size",
        "7",
        "--sink_size",
        "1",
        "--dtype",
        "bf16",
    ]
    text_embeds = os.environ.get("LIPFORCING_TEXT_EMBEDS")
    text_encoder = os.environ.get("LIPFORCING_TEXT_ENCODER")
    if text_embeds:
        command.extend(["--text_embeds_path", text_embeds])
    elif text_encoder:
        command.extend(["--text_encoder_path", text_encoder])
    else:
        raise RuntimeError(
            "请配置 LIPFORCING_TEXT_EMBEDS（48GB GPU 推荐）或 "
            "LIPFORCING_TEXT_ENCODER（约需 50GB 峰值）。"
        )

    proc = subprocess.run(
        command,
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"LipForcing 推理失败: {detail[-3000:]}")
    if not raw_out.exists():
        raise RuntimeError("LipForcing 推理结束但未生成视频。")


def _remote_inference(
    video: Path,
    audio: Path,
    raw_out: Path,
    num_latent_frames: int,
    timeout: int,
) -> None:
    base = os.environ["LIPFORCING_API_URL"].rstrip("/") + "/"
    api_key = os.environ.get("LIPFORCING_API_KEY", "")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with video.open("rb") as video_file, audio.open("rb") as audio_file:
        response = requests.post(
            urljoin(base, "v1/lipsync"),
            headers=headers,
            files={
                "video": (
                    video.name,
                    video_file,
                    mimetypes.guess_type(video.name)[0] or "video/mp4",
                ),
                "audio": (
                    audio.name,
                    audio_file,
                    mimetypes.guess_type(audio.name)[0] or "audio/wav",
                ),
            },
            data={"num_latent_frames": str(num_latent_frames)},
            timeout=600,
        )
    if response.status_code not in (200, 201, 202):
        raise RuntimeError(
            f"LipForcing Worker 提交失败 HTTP {response.status_code}: "
            f"{response.text[:1500]}"
        )
    if response.headers.get("content-type", "").startswith("video/"):
        raw_out.write_bytes(response.content)
        return

    submitted = response.json()
    job_id = submitted.get("id")
    if not job_id:
        raise RuntimeError(f"LipForcing Worker 未返回任务 ID: {submitted}")
    deadline = time.monotonic() + timeout
    job = submitted
    while str(job.get("status", "")).upper() not in _TERMINAL:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"LipForcing Worker 任务超时: {job_id}")
        time.sleep(10)
        status_response = requests.get(
            urljoin(base, f"v1/lipsync/{job_id}"),
            headers=headers,
            timeout=30,
        )
        if status_response.status_code != 200:
            raise RuntimeError(
                f"LipForcing Worker 查询失败 HTTP {status_response.status_code}: "
                f"{status_response.text[:1000]}"
            )
        job = status_response.json()

    status = str(job.get("status", "")).upper()
    if status != "COMPLETED":
        raise RuntimeError(f"LipForcing Worker 任务 {status}: {job.get('error')}")
    result_url = job.get("result_url") or f"v1/lipsync/{job_id}/result"
    with requests.get(
        urljoin(base, result_url), headers=headers, stream=True, timeout=600
    ) as download:
        download.raise_for_status()
        with raw_out.open("wb") as target:
            shutil.copyfileobj(download.raw, target)


def lipsync_lipforcing(
    video_path: str | Path,
    audio_path: str | Path,
    out_path: str | Path,
    timeout: int = 7200,
) -> Path:
    """执行开源 SOTA 口型同步，并验证 PRD 的时长、音轨和帧率约束。"""
    video = Path(video_path).absolute()
    audio = Path(audio_path).absolute()
    out = Path(out_path).absolute()
    for path in (video, audio):
        if not path.exists():
            raise FileNotFoundError(f"输入不存在: {path}")

    source_fps = _video_fps(video)
    audio_duration = _duration(audio)
    latent_frames = _num_latent_frames(audio_duration)
    with tempfile.TemporaryDirectory(prefix="lipforcing-") as tmp:
        tmp_dir = Path(tmp)
        prepared = tmp_dir / "input_25fps.mp4"
        raw_out = tmp_dir / "lipforcing_raw.mp4"
        _prepare_video(video, prepared)
        if lipforcing_remote_available():
            _remote_inference(
                prepared, audio, raw_out, latent_frames, timeout
            )
        else:
            _local_inference(
                prepared, audio, raw_out, latent_frames, timeout
            )
        if not raw_out.exists() or raw_out.stat().st_size < 1024:
            raise RuntimeError("LipForcing 输出不存在或文件异常过小。")
        _finalize_video(raw_out, audio, out, source_fps, audio_duration)
    final_duration = _duration(out)
    final_fps = _video_fps(out)
    if abs(final_duration - audio_duration) > 0.08:
        raise RuntimeError(
            f"LipForcing 成片时长不合格: video={final_duration:.3f}s, "
            f"audio={audio_duration:.3f}s"
        )
    if abs(final_fps - source_fps) > 0.05:
        raise RuntimeError(
            f"LipForcing 成片帧率不合格: output={final_fps:.3f}, "
            f"source={source_fps:.3f}"
        )
    return out
