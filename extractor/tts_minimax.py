"""MiniMax 语音克隆 TTS（付费兼容降级）。

流程（官方 Voice Cloning API）：
    1. POST /v1/files/upload (purpose=voice_clone) 上传参考音频 → file_id
    2. POST /v1/voice_clone 用 file_id 快速复刻 → voice_id（自定义）
    3. POST /v1/t2a_v2 用 voice_id 合成目标文案 → hex audio

环境变量：
    MINIMAX_API_KEY    必填
    MINIMAX_GROUP_ID   必填（URL query GroupId）
    MINIMAX_BASE_URL   默认 https://api.minimaxi.com（国内）；国际站 https://api.minimax.io
    MINIMAX_TTS_MODEL  默认 speech-2.5-hd-preview（可改 speech-02-hd 等）

同一参考音频复用同一 voice_id（按文件内容哈希生成），避免重复克隆计费。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import requests

_DEFAULT_BASE = "https://api.minimaxi.com"
_DEFAULT_MODEL = "speech-2.5-hd-preview"


def _cfg() -> tuple[str, str, str]:
    key = os.environ.get("MINIMAX_API_KEY")
    group = os.environ.get("MINIMAX_GROUP_ID")
    if not key or not group:
        raise ValueError(
            "未配置 MINIMAX_API_KEY / MINIMAX_GROUP_ID（MiniMax 开放平台获取）。"
        )
    base = os.environ.get("MINIMAX_BASE_URL", _DEFAULT_BASE).rstrip("/")
    return key, group, base


def _voice_id_for(audio: Path) -> str:
    digest = hashlib.md5(audio.read_bytes()).hexdigest()[:12]
    # MiniMax voice_id 要求字母开头、含数字，长度≥8
    return f"ipclone{digest}"


def _ensure_cloned(audio: Path, key: str, group: str, base: str) -> str:
    """上传参考音频并克隆音色；已克隆过的直接复用 voice_id。"""
    voice_id = _voice_id_for(audio)
    cache = audio.with_suffix(audio.suffix + ".minimax_voice.json")
    if cache.exists():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("voice_id") == voice_id:
            return voice_id

    headers = {"Authorization": f"Bearer {key}"}
    with audio.open("rb") as f:
        r = requests.post(
            f"{base}/v1/files/upload?GroupId={group}",
            headers=headers,
            data={"purpose": "voice_clone"},
            files={"file": (audio.name, f, "audio/wav")},
            timeout=120,
        )
    r.raise_for_status()
    payload = r.json()
    file_id = (payload.get("file") or {}).get("file_id")
    if not file_id:
        raise RuntimeError(f"MiniMax 上传失败: {payload}")

    r = requests.post(
        f"{base}/v1/voice_clone?GroupId={group}",
        headers={**headers, "Content-Type": "application/json"},
        json={"file_id": file_id, "voice_id": voice_id},
        timeout=300,
    )
    r.raise_for_status()
    payload = r.json()
    status = (payload.get("base_resp") or {}).get("status_code")
    if status not in (0, None):
        raise RuntimeError(f"MiniMax 克隆失败: {payload}")
    cache.write_text(
        json.dumps({"voice_id": voice_id, "file_id": file_id}, ensure_ascii=False),
        encoding="utf-8",
    )
    return voice_id


def clone_speak_minimax(
    text: str,
    prompt_audio: str | Path,
    out_path: str | Path,
    model: str | None = None,
    timeout: int = 600,
) -> Path:
    """参考音频克隆音色 → 合成 text，写出音频文件。"""
    key, group, base = _cfg()
    model = model or os.environ.get("MINIMAX_TTS_MODEL", _DEFAULT_MODEL)

    audio = Path(prompt_audio)
    if not audio.exists():
        raise FileNotFoundError(f"参考音频不存在: {audio}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    voice_id = _ensure_cloned(audio.absolute(), key, group, base)

    r = requests.post(
        f"{base}/v1/t2a_v2?GroupId={group}",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "text": text,
            "stream": False,
            "voice_setting": {"voice_id": voice_id, "speed": 1.0, "vol": 1.0},
            "audio_setting": {
                "sample_rate": 32000,
                "bitrate": 128000,
                "format": "wav",
                "channel": 1,
            },
        },
        timeout=timeout,
    )
    r.raise_for_status()
    payload = r.json()
    status = (payload.get("base_resp") or {}).get("status_code")
    if status != 0:
        raise RuntimeError(f"MiniMax TTS 失败: {payload.get('base_resp')}")
    hex_audio = (payload.get("data") or {}).get("audio")
    if not hex_audio:
        raise RuntimeError(f"MiniMax 无音频返回: {payload}")
    out_path.write_bytes(bytes.fromhex(hex_audio))
    return out_path


def minimax_available() -> bool:
    return bool(
        os.environ.get("MINIMAX_API_KEY") and os.environ.get("MINIMAX_GROUP_ID")
    )
