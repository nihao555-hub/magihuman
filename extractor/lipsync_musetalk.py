"""原视频对口型：MuseTalk V1.5（速度备选，画质弱于 LatentSync 1.6）。

MuseTalk 依赖与主环境冲突，通过独立 venv 子进程调用：
    MUSETALK_DIR  默认 ~/MuseTalk
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

_DEFAULT_DIR = os.path.expanduser("~/MuseTalk")


def _model_paths(repo: str, version: str) -> tuple[str, str]:
    if version == "v15":
        return "models/musetalkV15/unet.pth", "models/musetalkV15/musetalk.json"
    return "models/musetalk/pytorch_model.bin", "models/musetalk/musetalk.json"


def _python(repo: str) -> str:
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        p = os.path.join(repo, rel)
        if os.path.exists(p):
            return p
    raise RuntimeError(f"未找到 MuseTalk 虚拟环境: {repo}/.venv")


def lipsync_musetalk(
    video_path: str | Path,
    audio_path: str | Path,
    out_path: str | Path,
    version: str = "v15",
    bbox_shift: int = 0,
    ffmpeg_path: str = "/usr/bin",
    timeout: int = 7200,
) -> Path:
    repo = os.environ.get("MUSETALK_DIR", _DEFAULT_DIR)
    venv_py = _python(repo)

    video_path = Path(video_path).absolute()
    audio_path = Path(audio_path).absolute()
    out_path = Path(out_path).absolute()
    for p in (video_path, audio_path):
        if not p.exists():
            raise FileNotFoundError(f"输入不存在: {p}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    unet_path, unet_config = _model_paths(repo, version)

    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = os.path.join(tmp, "task.yaml")
        result_dir = os.path.join(tmp, "results")
        lines = [
            "task_0:",
            f'  video_path: "{video_path}"',
            f'  audio_path: "{audio_path}"',
        ]
        if bbox_shift:
            lines.append(f"  bbox_shift: {bbox_shift}")
        Path(cfg_path).write_text("\n".join(lines) + "\n", encoding="utf-8")

        proc = subprocess.run(
            [
                venv_py, "-m", "scripts.inference",
                "--inference_config", cfg_path,
                "--result_dir", result_dir,
                "--unet_model_path", unet_path,
                "--unet_config", unet_config,
                "--version", version,
                "--ffmpeg_path", ffmpeg_path,
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"MuseTalk 推理失败: {proc.stderr[-2000:]}")

        produced = sorted(
            Path(result_dir).rglob("*.mp4"), key=lambda p: p.stat().st_mtime
        )
        if not produced:
            raise RuntimeError(f"MuseTalk 未产出视频。stderr: {proc.stderr[-1000:]}")
        shutil.move(str(produced[-1]), str(out_path))
    return out_path
