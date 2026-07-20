"""模力方舟（MoArk）付费 API：声音克隆 TTS 兜底。

鉴权：环境变量 MOARK_API_KEY（或 MOARK_TOKEN）。
Base URL：MOARK_BASE_URL，默认 https://api.moark.com/v1

默认 TTS 模型：IndexTTS-2（口播/配音零样本克隆，模力方舟侧最强对应之一）。
可通过 MOARK_TTS_MODEL 覆盖为 CosyVoice3 / Qwen3-TTS / Step-Audio-TTS-3B 等。

参考音频：
- 公网 URL → prompt_audio_url
- 本地文件 → multipart 字段 prompt_audio（平台若只接受 URL，请改传 prompt_audio_url）
"""

from __future__ import annotations

import os
from pathlib import Path

import requests

_DEFAULT_BASE = "https://api.moark.com/v1"
# 口播场景默认：IndexTTS-2；通用音质可改 CosyVoice3 / Qwen3-TTS
_DEFAULT_TTS_MODEL = "IndexTTS-2"


def _api_key() -> str:
    key = os.environ.get("MOARK_API_KEY") or os.environ.get("MOARK_TOKEN")
    if not key:
        raise ValueError(
            "未设置 MOARK_API_KEY（模力方舟访问令牌）。"
            "请在环境变量或 .env 中配置。"
        )
    return key


def _base_url() -> str:
    return os.environ.get("MOARK_BASE_URL", _DEFAULT_BASE).rstrip("/")


def _resolve_prompt_url(
    prompt_audio: str | Path | None,
    prompt_audio_url: str | None,
) -> tuple[str | None, Path | None]:
    """返回 (公网URL, 本地路径)；优先 URL。"""
    if prompt_audio_url:
        return prompt_audio_url, None
    if prompt_audio is None:
        return None, None
    s = str(prompt_audio)
    if s.startswith("http://") or s.startswith("https://"):
        return s, None
    p = Path(s)
    if not p.exists():
        raise FileNotFoundError(f"参考音频不存在: {p}")
    return None, p.absolute()


def clone_speak_moark(
    text: str,
    out_path: str | Path,
    prompt_audio: str | Path | None = None,
    prompt_text: str | None = None,
    prompt_audio_url: str | None = None,
    model: str | None = None,
    timeout: int = 600,
) -> Path:
    """调用模力方舟 TTS 做零样本声音克隆，写出音频文件。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = model or os.environ.get("MOARK_TTS_MODEL", _DEFAULT_TTS_MODEL)
    url, local = _resolve_prompt_url(prompt_audio, prompt_audio_url)
    if url is None and local is None:
        raise ValueError("模力方舟克隆需提供 prompt_audio 或 prompt_audio_url")

    headers = {"Authorization": f"Bearer {_api_key()}"}
    endpoint = f"{_base_url()}/audio/speech"

    # 路径 A：公网 URL + OpenAI 兼容 JSON（官方文档主路径）
    if url is not None:
        from openai import OpenAI

        client = OpenAI(base_url=_base_url(), api_key=_api_key())
        extra: dict = {"prompt_audio_url": url}
        if prompt_text:
            extra["prompt_text"] = prompt_text
        resp = client.audio.speech.create(
            model=model,
            input=text,
            voice="alloy",
            extra_body=extra,
        )
        out_path.write_bytes(resp.content)
        return out_path

    # 路径 B：本地文件 multipart（部分模型支持直接传文件）
    assert local is not None
    mime = "audio/wav" if local.suffix.lower() == ".wav" else "application/octet-stream"
    data = {
        "model": model,
        "input": text,
        "voice": "alloy",
    }
    if prompt_text:
        data["prompt_text"] = prompt_text
    with local.open("rb") as f:
        files = {"prompt_audio": (local.name, f, mime)}
        r = requests.post(
            endpoint, headers=headers, data=data, files=files, timeout=timeout
        )
    if r.status_code >= 400:
        # 回退：部分网关只要 prompt_audio_url，给出明确错误
        raise RuntimeError(
            f"模力方舟 TTS 失败 HTTP {r.status_code}: {r.text[:800]}。"
            "若提示需要 URL，请改传公网可访问的 prompt_audio_url。"
        )
    ctype = r.headers.get("content-type", "")
    if "application/json" in ctype:
        payload = r.json()
        file_url = (
            payload.get("url")
            or payload.get("audio_url")
            or (payload.get("output") or {}).get("file_url")
        )
        if not file_url:
            raise RuntimeError(f"模力方舟返回 JSON 但无音频地址: {payload}")
        audio = requests.get(file_url, timeout=timeout)
        audio.raise_for_status()
        out_path.write_bytes(audio.content)
    else:
        out_path.write_bytes(r.content)
    return out_path


def moark_available() -> bool:
    return bool(os.environ.get("MOARK_API_KEY") or os.environ.get("MOARK_TOKEN"))
