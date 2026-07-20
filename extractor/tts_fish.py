"""Fish Audio S2 Pro 本地声音克隆（高显存旧部署路径）。

官方：https://github.com/fishaudio/fish-speech （S2-Pro，Dual-AR 4B）
Seed-TTS Eval 中文 WER 0.54%，开源侧音质领先。

依赖独立仓库与本地 API 服务（与主环境隔离）：
    FISH_SPEECH_DIR   仓库路径（默认 ~/fish-speech）
    FISH_SPEECH_URL   TTS 接口（默认 http://127.0.0.1:8080/v1/tts）

启动服务示例：
    cd ~/fish-speech
    hf download fishaudio/s2-pro --local-dir checkpoints/s2-pro
    python tools/api_server.py \\
        --llama-checkpoint-path checkpoints/s2-pro \\
        --decoder-checkpoint-path checkpoints/s2-pro/codec.pth \\
        --listen 127.0.0.1:8080
"""

from __future__ import annotations

import os
from pathlib import Path

import requests

_DEFAULT_URL = "http://127.0.0.1:8080/v1/tts"


def clone_speak_fish(
    text: str,
    prompt_audio: str | Path,
    out_path: str | Path,
    prompt_text: str | None = None,
    timeout: int = 3600,
) -> Path:
    """调用本地 Fish Speech S2 Pro 服务做零样本克隆。"""
    out_path = Path(out_path).absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_audio = Path(prompt_audio).absolute()
    if not prompt_audio.exists():
        raise FileNotFoundError(f"参考音频不存在: {prompt_audio}")

    url = os.environ.get("FISH_SPEECH_URL", _DEFAULT_URL)
    audio_bytes = prompt_audio.read_bytes()
    ref_text = prompt_text or ""

    # Fish Speech HTTP API：msgpack ServeTTSRequest；无 ormsgpack 时退回 JSON
    payload = {
        "text": text,
        "references": [{"audio": audio_bytes, "text": ref_text}],
        "reference_id": None,
        "format": "wav",
        "streaming": False,
        "use_memory_cache": "off",
        "chunk_length": 300,
        "top_p": 0.8,
        "repetition_penalty": 1.1,
        "temperature": 0.8,
        "max_new_tokens": 1024,
    }

    headers = {"content-type": "application/json"}
    api_key = os.environ.get("FISH_SPEECH_API_KEY")
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"

    try:
        import ormsgpack
        from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest

        pydantic_data = ServeTTSRequest(
            text=text,
            references=[ServeReferenceAudio(audio=audio_bytes, text=ref_text)],
            format="wav",
            streaming=False,
            use_memory_cache="off",
        )
        body = ormsgpack.packb(pydantic_data, option=ormsgpack.OPT_SERIALIZE_PYDANTIC)
        r = requests.post(
            url,
            params={"format": "msgpack"},
            data=body,
            headers={
                **headers,
                "content-type": "application/msgpack",
            },
            timeout=timeout,
        )
    except ImportError:
        # 主环境未装 fish_speech / ormsgpack：走 JSON（需服务端支持）
        # audio 用 base64，兼容常见反代
        import base64

        payload["references"] = [
            {
                "audio": base64.b64encode(audio_bytes).decode("ascii"),
                "text": ref_text,
            }
        ]
        r = requests.post(url, json=payload, headers=headers, timeout=timeout)

    if r.status_code != 200:
        raise RuntimeError(
            f"Fish Speech S2 推理失败 HTTP {r.status_code}: {r.text[:1500]}。"
            f"请确认已启动 S2-Pro 服务（FISH_SPEECH_URL={url}）。"
        )
    out_path.write_bytes(r.content)
    if out_path.stat().st_size < 100:
        raise RuntimeError(f"Fish Speech 输出异常过小: {out_path}")
    return out_path


def fish_server_healthy(url: str | None = None, timeout: float = 2.0) -> bool:
    base = (url or os.environ.get("FISH_SPEECH_URL", _DEFAULT_URL)).rstrip("/")
    health = base.replace("/v1/tts", "/v1/health")
    if not health.endswith("/v1/health"):
        health = base.rsplit("/", 1)[0] + "/health"
    try:
        r = requests.get(health, timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False
