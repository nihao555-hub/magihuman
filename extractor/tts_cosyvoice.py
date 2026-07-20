"""CosyVoice3 零样本声音克隆（FunAudioLLM 开源，独立虚拟环境子进程运行）。

CosyVoice 要求 torch 2.3.1，与 IndexTTS-2（torch 2.8）和主环境冲突，
因此在其仓库自带 .venv 中以子进程方式调用：
    COSYVOICE_DIR    CosyVoice 仓库路径（默认 D:/CosyVoice）
    COSYVOICE_MODEL  模型目录（默认 {COSYVOICE_DIR}/pretrained_models/Fun-CosyVoice3-0.5B）

有 CUDA 且显存 ≥8GB 时用 GPU + fp16；<8GB 时按 PRD 自动走 CPU（较慢但稳定）。
零样本克隆：参考音频 + instruct2 自然语言控制情感/语速（比 plain zero_shot 更自然）。
可选 prompt_text（legacy zero_shot）；默认走 instruct2，instruct 示例：
  You are a helpful assistant. 请用自然、亲切、有感染力的短视频口播语气，语速适中。<|endofprompt|>
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

_DEFAULT_DIR = "D:/CosyVoice"

_DEFAULT_INSTRUCT = (
    "You are a helpful assistant. "
    "请模仿参考音频的说话方式，用自然、热情、有感染力的短视频口播语气，"
    "语速适中偏快，抑扬顿挫，带真实情绪起伏，绝对不要念稿感或机器播报感。"
    "<|endofprompt|>"
)

_ZERO_SHOT_PREFIX = "You are a helpful assistant.<|endofprompt|>"


def _format_zero_shot_prompt(ref_transcript: str) -> str:
    """CosyVoice3 零样本：prompt_text 需为参考音频原文，音色还原更准。"""
    t = ref_transcript.strip()
    if not t:
        return ""
    if "<|endofprompt|>" in t:
        return t
    return _ZERO_SHOT_PREFIX + t


def _add_breath_pauses(text: str) -> str:
    """在标点处插入 [breath]，增强口语节奏（CosyVoice3 fine-grained）。"""
    import re

    parts = re.split(r"([，。！？、；：])", text)
    out: list[str] = []
    for i, p in enumerate(parts):
        out.append(p)
        if p in "，。！？、；：" and i + 1 < len(parts):
            out.append("[breath]")
    return "".join(out)


def _vram_gb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        return None


def _use_cpu_only() -> bool:
    """PRD HW-002：<8GB 显存时 TTS 默认走 CPU；设 COSYVOICE_ALLOW_GPU=1 可强制尝试 GPU。"""
    if os.environ.get("COSYVOICE_ALLOW_GPU", "").lower() in ("1", "true", "yes"):
        return False
    if os.environ.get("COSYVOICE_FORCE_CPU", "").lower() in ("1", "true", "yes"):
        return True
    vram = _vram_gb()
    return vram is not None and vram < 8.0

_INFER_SNIPPET = """
import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'third_party/Matcha-TTS')

import torch
import torchaudio
from cosyvoice.cli.cosyvoice import CosyVoice3

model_dir, text, prompt_audio, prompt_text, instruct_text, fine_grained, text_frontend, out_path = sys.argv[1:9]

use_gpu = torch.cuda.is_available()
model = CosyVoice3(model_dir, load_trt=False, fp16=use_gpu)
tf = text_frontend.lower() not in ("0", "false", "no")
fg = fine_grained.lower() in ("1", "true", "yes")

chunks = []
# 有参考原文时优先 zero_shot（音色还原最好），instruct 作风格补充
if prompt_text.strip():
    if "<|endofprompt|>" not in prompt_text:
        prompt_text = "You are a helpful assistant.<|endofprompt|>" + prompt_text
    infer = model.inference_zero_shot(text, prompt_text, prompt_audio, stream=False, text_frontend=tf)
elif instruct_text.strip():
    if "<|endofprompt|>" not in instruct_text:
        instruct_text = instruct_text.rstrip() + "<|endofprompt|>"
    infer = model.inference_instruct2(text, instruct_text, prompt_audio, stream=False, text_frontend=tf)
else:
    default_instruct = (
        "You are a helpful assistant. "
        "请模仿参考音频的说话方式，用自然、热情、有感染力的短视频口播语气，"
        "语速适中偏快，抑扬顿挫，带真实情绪起伏，绝对不要念稿感或机器播报感。"
        "<|endofprompt|>"
    )
    infer = model.inference_instruct2(text, default_instruct, prompt_audio, stream=False, text_frontend=tf)

for res in infer:
    chunks.append(res["tts_speech"])
audio = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
torchaudio.save(out_path, audio, model.sample_rate)
print("COSY_INFER_OK", out_path)
"""


def clone_speak_cosyvoice(
    text: str,
    prompt_audio: str | Path,
    out_path: str | Path,
    prompt_text: str | None = None,
    instruct_text: str | None = None,
    ref_transcript: str | None = None,
    fine_grained: bool = True,
    text_frontend: bool = False,
    timeout: int = 3600,
) -> Path:
    """用参考音频音色朗读 text，写出 wav。

    ref_transcript：参考音频 ASR 原文，有则走 zero_shot（音色更准）。
    fine_grained：在标点处插入 [breath] 增强口语感。
    text_frontend=False：更接近官网 demo 的自然韵律。
    """
    repo = os.environ.get("COSYVOICE_DIR", _DEFAULT_DIR)
    model_dir = os.environ.get(
        "COSYVOICE_MODEL",
        os.path.join(repo, "pretrained_models", "Fun-CosyVoice3-0.5B"),
    )
    out_path = Path(out_path).absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    instruct = instruct_text or os.environ.get("COSYVOICE_INSTRUCT", _DEFAULT_INSTRUCT)
    transcript = ref_transcript or prompt_text or ""
    if transcript and "<|endofprompt|>" not in transcript:
        transcript = _format_zero_shot_prompt(transcript)
    speak_text = _add_breath_pauses(text) if fine_grained else text

    venv_py = None
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        p = os.path.join(repo, rel)
        if os.path.exists(p):
            venv_py = p
            break
    if venv_py is None:
        raise RuntimeError(f"CosyVoice venv 不存在: {repo}/.venv")

    env = dict(os.environ)
    if _use_cpu_only():
        env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join([
        repo,
        os.path.join(repo, "third_party", "Matcha-TTS"),
        env.get("PYTHONPATH", ""),
    ]).strip(os.pathsep)

    proc = subprocess.run(
        [
            venv_py, "-c", _INFER_SNIPPET,
            model_dir, speak_text, str(Path(prompt_audio).absolute()),
            transcript, instruct,
            "1" if fine_grained else "0",
            "1" if text_frontend else "0",
            str(out_path),
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip() or (proc.stdout or "").strip()
        raise RuntimeError(
            f"CosyVoice3 推理失败(exit={proc.returncode}): {detail[-2000:]}"
        )
    if not out_path.exists():
        raise RuntimeError(f"CosyVoice3 未产出音频: {out_path}")
    return out_path
