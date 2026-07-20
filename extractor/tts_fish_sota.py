"""Fish Audio S2.1-Pro 云端声音克隆（2026.7 质量主引擎）。

S2.1-Pro 是 S2-Pro 的后继生产模型，支持 83 种语言、零样本克隆和
方括号自然语言情感控制。RTX 3060 6GB 无法本地运行 4B S2，因此走官方 API。
"""

from __future__ import annotations

import os
from pathlib import Path

import requests

_DEFAULT_URL = "https://api.fish.audio/v1/tts"
_DEFAULT_MODEL = "s2.1-pro"
_DEFAULT_STYLE = (
    "自然、热情、有感染力的真人短视频口播，抑扬顿挫，"
    "有真实情绪起伏，不要机器播报感"
)


def fish_sota_available() -> bool:
    return bool(os.environ.get("FISH_API_KEY"))


def _pack(payload: dict) -> bytes:
    try:
        import ormsgpack

        return ormsgpack.packb(payload)
    except ImportError:
        try:
            import msgpack
        except ImportError as exc:
            raise RuntimeError(
                "Fish S2.1-Pro 需要 ormsgpack（执行 pip install ormsgpack）。"
            ) from exc
        return msgpack.packb(payload, use_bin_type=True)


def clone_speak_fish_sota(
    text: str,
    prompt_audio: str | Path,
    out_path: str | Path,
    prompt_text: str | None = None,
    timeout: int = 3600,
) -> Path:
    """用 S2.1-Pro 零样本克隆音色，并按自然语言描述控制情感。"""
    api_key = os.environ.get("FISH_API_KEY")
    if not api_key:
        raise ValueError(
            "未配置 FISH_API_KEY，无法调用 Fish Audio S2.1-Pro。"
        )

    prompt_audio = Path(prompt_audio).absolute()
    if not prompt_audio.exists():
        raise FileNotFoundError(f"参考音频不存在: {prompt_audio}")
    if not (prompt_text or "").strip():
        raise ValueError(
            "Fish S2.1-Pro 零样本克隆需要 prompt_text（参考音频准确原文），"
            "否则音色和韵律相似度会明显下降。"
        )

    style = os.environ.get("FISH_S2_STYLE", _DEFAULT_STYLE).strip()
    styled_text = text
    if style and not text.lstrip().startswith("["):
        styled_text = f"[{style}] {text}"

    payload = {
        "text": styled_text,
        "references": [
            {
                "audio": prompt_audio.read_bytes(),
                "text": prompt_text.strip(),
            }
        ],
        "reference_id": None,
        "format": "wav",
        "streaming": False,
        "normalize": True,
        "prosody": {"speed": 1.0, "volume": 0},
        "temperature": 0.7,
        "top_p": 0.7,
        "repetition_penalty": 1.2,
        "max_new_tokens": 2048,
        "condition_on_previous_chunks": True,
    }
    model = os.environ.get("FISH_TTS_MODEL", _DEFAULT_MODEL)
    response = requests.post(
        os.environ.get("FISH_API_URL", _DEFAULT_URL),
        data=_pack(payload),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/msgpack",
            "model": model,
        },
        timeout=timeout,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Fish Audio {model} 推理失败 HTTP {response.status_code}: "
            f"{response.text[:1500]}"
        )

    out_path = Path(out_path).absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(response.content)
    if out_path.stat().st_size < 100:
        raise RuntimeError(f"Fish Audio 输出异常过小: {out_path}")
    return out_path
