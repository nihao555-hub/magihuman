"""Sync Labs sync-3 云端原视频对口型（2026.7 生产质量主引擎）。

sync-3 支持 4K 原生输出、遮挡检测、极端角度和全镜头处理。当前机器的
6GB 显存无法部署 2026 年 14B 级本地 SOTA，因此质量模式使用官方云 API。
"""

from __future__ import annotations

import json
import mimetypes
import os
import shutil
import time
from pathlib import Path

import requests

_BASE_URL = "https://api.sync.so/v2"
_MAX_DIRECT_UPLOAD = 20 * 1024 * 1024
_TERMINAL = {"COMPLETED", "FAILED", "REJECTED"}


def sync3_available() -> bool:
    return bool(os.environ.get("SYNC_API_KEY"))


def _mime(path: Path, fallback: str) -> str:
    return mimetypes.guess_type(path.name)[0] or fallback


def lipsync_sync3(
    video_path: str | Path,
    audio_path: str | Path,
    out_path: str | Path,
    timeout: int = 7200,
    poll_interval: float = 10.0,
) -> Path:
    """上传原视频和驱动音频，等待 sync-3 完成并下载成片。"""
    api_key = os.environ.get("SYNC_API_KEY")
    if not api_key:
        raise ValueError("未配置 SYNC_API_KEY，无法调用 Sync Labs sync-3。")

    video = Path(video_path).absolute()
    audio = Path(audio_path).absolute()
    out = Path(out_path).absolute()
    for path in (video, audio):
        if not path.exists():
            raise FileNotFoundError(f"输入不存在: {path}")
        if path.stat().st_size > _MAX_DIRECT_UPLOAD:
            raise RuntimeError(
                f"Sync-3 直接上传限制 20MB，文件过大: {path}。"
                "请先按目标音频裁剪/对齐视频，或提供公网素材 URL。"
            )

    base_url = os.environ.get("SYNC_API_URL", _BASE_URL).rstrip("/")
    headers = {"x-api-key": api_key}
    model = os.environ.get("SYNC_MODEL", "sync-3")
    with video.open("rb") as video_file, audio.open("rb") as audio_file:
        response = requests.post(
            f"{base_url}/generate",
            headers=headers,
            files={
                "video": (video.name, video_file, _mime(video, "video/mp4")),
                "audio": (audio.name, audio_file, _mime(audio, "audio/wav")),
            },
            data={
                "model": model,
                "options": json.dumps({"sync_mode": "cut_off"}),
                "outputFileName": out.stem,
            },
            timeout=300,
        )
    if response.status_code not in (200, 201, 202):
        raise RuntimeError(
            f"Sync-3 提交失败 HTTP {response.status_code}: {response.text[:1500]}"
        )
    submitted = response.json()
    job_id = submitted.get("id")
    if not job_id:
        raise RuntimeError(f"Sync-3 未返回任务 ID: {submitted}")

    deadline = time.monotonic() + timeout
    generation = submitted
    while str(generation.get("status", "")).upper() not in _TERMINAL:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Sync-3 任务超时: {job_id}")
        time.sleep(poll_interval)
        status_response = requests.get(
            f"{base_url}/generate/{job_id}",
            headers=headers,
            params={"wait": "true", "timeout": 10},
            timeout=30,
        )
        if status_response.status_code != 200:
            raise RuntimeError(
                f"Sync-3 查询失败 HTTP {status_response.status_code}: "
                f"{status_response.text[:1000]}"
            )
        generation = status_response.json()

    status = str(generation.get("status", "")).upper()
    if status != "COMPLETED":
        raise RuntimeError(
            f"Sync-3 任务 {status}: "
            f"{generation.get('error') or generation.get('errorCode') or generation}"
        )
    output_url = generation.get("outputUrl") or generation.get("output_url")
    if not output_url:
        raise RuntimeError(f"Sync-3 已完成但无输出 URL: {generation}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(output_url, stream=True, timeout=300) as download:
        download.raise_for_status()
        with out.open("wb") as target:
            shutil.copyfileobj(download.raw, target)
    if out.stat().st_size < 1024:
        raise RuntimeError(f"Sync-3 输出异常过小: {out}")
    return out
