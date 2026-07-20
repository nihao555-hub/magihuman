"""GRS AI 图片生成客户端（gpt-image-2，旧版 API）。

用途：第⑦步 AI 封面背景生成、第⑥步关键词素材兜底生成。

接口（Host + 路径）：
    POST /v1/draw/completions   提交任务（webHook="-1" 立即返回任务 id）
    POST /v1/draw/result        轮询结果（status: running/succeeded/failed）

环境变量：
    GRSAI_API_KEY      必填
    GRSAI_BASE_URL     默认 https://grsai.dakka.com.cn（国内直连）
    GRSAI_IMAGE_MODEL  默认 gpt-image-2
"""

from __future__ import annotations

import base64
import mimetypes
import os
import time
from pathlib import Path

import requests

_DEFAULT_BASE = "https://grsai.dakka.com.cn"
_DEFAULT_MODEL = "gpt-image-2"


def grsai_available() -> bool:
    return bool(os.environ.get("GRSAI_API_KEY"))


def _headers() -> dict:
    key = os.environ.get("GRSAI_API_KEY")
    if not key:
        raise ValueError("未配置 GRSAI_API_KEY，无法调用 gpt-image-2。")
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }


def _base() -> str:
    return os.environ.get("GRSAI_BASE_URL", _DEFAULT_BASE).rstrip("/")


def _encode_reference(path: str | Path) -> str:
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _submit(payload: dict, timeout: int) -> str:
    response = requests.post(
        f"{_base()}/v1/draw/completions",
        headers=_headers(),
        json=payload,
        timeout=timeout,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"gpt-image-2 提交失败 HTTP {response.status_code}: {response.text[:800]}"
        )
    body = response.json()
    if body.get("code") != 0 or not (body.get("data") or {}).get("id"):
        raise RuntimeError(f"gpt-image-2 提交异常: {body}")
    return body["data"]["id"]


def _poll(task_id: str, timeout: int, interval: float = 3.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"gpt-image-2 任务超时: {task_id}")
        response = requests.post(
            f"{_base()}/v1/draw/result",
            headers=_headers(),
            json={"id": task_id},
            timeout=30,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"gpt-image-2 查询失败 HTTP {response.status_code}: "
                f"{response.text[:500]}"
            )
        body = response.json()
        if body.get("code") == -22:
            raise RuntimeError(f"gpt-image-2 任务不存在: {task_id}")
        data = body.get("data") or {}
        status = data.get("status")
        if status == "succeeded":
            return data
        if status == "failed":
            raise RuntimeError(
                f"gpt-image-2 生成失败: {data.get('failure_reason')} "
                f"{data.get('error')}"
            )
        time.sleep(interval)


def generate_image(
    prompt: str,
    out_path: str | Path,
    aspect: str = "1024x1024",
    reference_images: list[str | Path] | None = None,
    quality: str = "high",
    timeout: int = 300,
    retries: int = 1,
) -> Path:
    """生成一张图并下载到 out_path；失败原因为 error 时按官方建议重试一次。"""
    payload: dict = {
        "model": os.environ.get("GRSAI_IMAGE_MODEL", _DEFAULT_MODEL),
        "prompt": prompt,
        "aspectRatio": aspect,
        "quality": quality,
        "webHook": "-1",
        "shutProgress": True,
    }
    if reference_images:
        payload["urls"] = [
            str(r) if str(r).startswith("http") else _encode_reference(r)
            for r in reference_images
        ]

    last_error: Exception | None = None
    for _ in range(retries + 1):
        try:
            task_id = _submit(payload, timeout=60)
            data = _poll(task_id, timeout=timeout)
            results = data.get("results") or []
            url = (results[0] or {}).get("url") if results else data.get("url")
            if not url:
                raise RuntimeError(f"gpt-image-2 无结果 URL: {data}")
            out_path = Path(out_path).absolute()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(url, stream=True, timeout=120) as download:
                download.raise_for_status()
                out_path.write_bytes(download.content)
            if out_path.stat().st_size < 1024:
                raise RuntimeError("gpt-image-2 下载结果异常过小")
            return out_path
        except (RuntimeError, TimeoutError, requests.RequestException) as exc:
            last_error = exc
    raise RuntimeError(f"gpt-image-2 多次尝试仍失败: {last_error}")
