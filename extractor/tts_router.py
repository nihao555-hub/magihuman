"""声音克隆路由：Fish Audio S2.1-Pro（2026.7 主选）+ 显式降级引擎。

引擎：
    fish-s2.1        Fish Audio S2.1-Pro 云 API（当前质量主选）
    indextts         IndexTTS2 本地旧路径
    cosyvoice        CosyVoice3 本地旧路径
    minimax          MiniMax 闭源 TTS（付费降级）
    moark            模力方舟 Serverless（备用付费）
    fish-s2-local    Fish Audio S2 Pro 本地服务（需 ≥24GB 显存）
    auto             S2.1-Pro（若有 key）→ 本地旧路径 → 付费旧路径
"""

from __future__ import annotations

import os
from pathlib import Path


def _local_vram_gb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        return None


def _try_local_tts(
    text: str,
    prompt_audio: str | Path,
    out_path: str | Path,
    prompt_text: str | None,
) -> tuple[Path, str]:
    """按显存选择本地 TTS：<8GB 优先 CosyVoice3（CPU），否则 IndexTTS-2 → CosyVoice3。"""
    from .remote_gpu import remote_ai_enabled

    vram = _local_vram_gb()
    order = ["indextts"] if remote_ai_enabled() else (
        ["cosyvoice", "indextts"]
        if vram is not None and vram < 8.0
        else ["indextts", "cosyvoice"]
    )
    errors: list[str] = []
    for name in order:
        try:
            if name == "indextts":
                from .tts_indextts import clone_speak_indextts

                out = clone_speak_indextts(text, prompt_audio, out_path)
                return out, (
                    "indextts-2(remote-4090)"
                    if remote_ai_enabled()
                    else "indextts-2(local)"
                )
            from .tts_cosyvoice import clone_speak_cosyvoice

            out = clone_speak_cosyvoice(
                text, prompt_audio, out_path,
                prompt_text=prompt_text,
            )
            return out, "cosyvoice-3(local-cpu)" if (vram or 0) < 8 else "cosyvoice-3(local)"
        except Exception as e:
            errors.append(f"{name}: {e}")
    raise RuntimeError("; ".join(errors))


def _try_paid(
    text: str,
    prompt_audio: str | Path,
    out_path: str | Path,
    prompt_text: str | None,
    prompt_audio_url: str | None,
    moark_model: str | None,
    local_err: Exception,
) -> tuple[Path, str]:
    from .moark import moark_available
    from .tts_minimax import minimax_available

    if minimax_available():
        from .tts_minimax import clone_speak_minimax

        out = clone_speak_minimax(text, prompt_audio, out_path)
        return out, f"minimax:{os.environ.get('MINIMAX_TTS_MODEL', 'speech-2.5-hd-preview')}"
    if moark_available():
        from .moark import clone_speak_moark

        out = clone_speak_moark(
            text,
            out_path,
            prompt_audio=prompt_audio,
            prompt_text=prompt_text,
            prompt_audio_url=prompt_audio_url,
            model=moark_model,
        )
        return out, f"moark:{moark_model or os.environ.get('MOARK_TTS_MODEL', 'IndexTTS-2')}"
    raise RuntimeError(
        f"本地 IndexTTS-2 失败，且未配置 MiniMax/模力方舟付费兜底: {local_err}"
    ) from local_err


def clone_speak(
    text: str,
    prompt_audio: str | Path,
    out_path: str | Path,
    prompt_text: str | None = None,
    prompt_audio_url: str | None = None,
    engine: str | None = None,
    moark_model: str | None = None,
) -> tuple[Path, str]:
    """返回 (输出路径, 实际使用的引擎名)。"""
    engine = (engine or os.environ.get("TTS_ENGINE", "auto")).lower()

    if engine in ("fish-s2.1", "fish-s2.1-pro", "fish-sota", "fish-cloud"):
        from .tts_fish_sota import clone_speak_fish_sota

        out = clone_speak_fish_sota(
            text, prompt_audio, out_path, prompt_text=prompt_text,
        )
        return out, f"fish-audio:{os.environ.get('FISH_TTS_MODEL', 's2.1-pro')}"

    if engine == "auto":
        from .tts_fish_sota import fish_sota_available

        if fish_sota_available():
            try:
                from .tts_fish_sota import clone_speak_fish_sota

                out = clone_speak_fish_sota(
                    text, prompt_audio, out_path, prompt_text=prompt_text,
                )
                return out, (
                    f"fish-audio:{os.environ.get('FISH_TTS_MODEL', 's2.1-pro')}"
                )
            except Exception:
                # auto 保留旧引擎降级；显式 fish-s2.1 则直接暴露错误。
                pass
        try:
            out, used = _try_local_tts(text, prompt_audio, out_path, prompt_text)
            return out, used
        except Exception as local_err:
            return _try_paid(
                text, prompt_audio, out_path,
                prompt_text, prompt_audio_url, moark_model, local_err,
            )

    if engine == "indextts":
        from .tts_indextts import clone_speak_indextts
        from .remote_gpu import remote_ai_enabled

        out = clone_speak_indextts(text, prompt_audio, out_path)
        return out, (
            "indextts-2(remote-4090)"
            if remote_ai_enabled()
            else "indextts-2(local)"
        )

    if engine == "minimax":
        from .tts_minimax import clone_speak_minimax

        out = clone_speak_minimax(text, prompt_audio, out_path)
        return out, f"minimax:{os.environ.get('MINIMAX_TTS_MODEL', 'speech-2.5-hd-preview')}"

    if engine == "moark":
        from .moark import clone_speak_moark

        out = clone_speak_moark(
            text,
            out_path,
            prompt_audio=prompt_audio,
            prompt_text=prompt_text,
            prompt_audio_url=prompt_audio_url,
            model=moark_model,
        )
        return out, f"moark:{moark_model or os.environ.get('MOARK_TTS_MODEL', 'IndexTTS-2')}"

    if engine in ("fish-s2-local", "fish-local", "fish_s2_local"):
        from .tts_fish import clone_speak_fish

        out = clone_speak_fish(text, prompt_audio, out_path, prompt_text=prompt_text)
        return out, "fish-s2-pro(local)"

    if engine == "cosyvoice":
        from .tts_cosyvoice import clone_speak_cosyvoice

        out = clone_speak_cosyvoice(
            text, prompt_audio, out_path, prompt_text=prompt_text,
        )
        return out, "cosyvoice-3(local)"

    raise ValueError(
        f"未知 TTS 引擎: {engine}。"
        "可选: fish-s2.1 | auto | indextts | cosyvoice | minimax | moark "
        "| fish-s2-local"
    )
