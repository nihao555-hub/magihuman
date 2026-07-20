"""IndexTTS2 零样本声音克隆（B 站开源，独立 uv 虚拟环境运行）。

IndexTTS2 依赖 torch 2.8 / transformers 4.52，与主环境（FunASR/CosyVoice）冲突，
因此通过 `uv run` 在其自带 .venv 中以子进程方式调用：
    INDEXTTS_DIR  IndexTTS 仓库路径（默认 ~/index-tts，其内含 checkpoints/ 模型）

相比 CosyVoice2 无需 prompt_text（只要参考音频），情感表现力更强，但模型更大（CPU 更慢）。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_DEFAULT_DIR = os.path.expanduser("~/index-tts")

_INFER_SNIPPET = """
import sys
import indextts.infer_v2 as _iv2

# 跳过 QwenEmotion（仅文字情感控制用，克隆用不到）：
# 省约 1.1GB 内存，且避免低内存机器上 accelerate 磁盘 offload 报错。
class _NoQwenEmotion:
    def __init__(self, model_dir):
        pass

    def inference(self, text):
        raise RuntimeError("QwenEmotion disabled (emo text control unavailable)")

_iv2.QwenEmotion = _NoQwenEmotion

text, prompt_audio, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
import torch
_use_gpu = torch.cuda.is_available()
tts = _iv2.IndexTTS2(
    cfg_path="checkpoints/config.yaml",
    model_dir="checkpoints",
    use_fp16=_use_gpu,  # GPU 上用 fp16 省显存（6GB 可跑），CPU 上 fp32
    use_cuda_kernel=False,
    use_deepspeed=False,
)
tts.infer(spk_audio_prompt=prompt_audio, text=text, output_path=out_path)
"""


def clone_speak_indextts(
    text: str,
    prompt_audio: str | Path,
    out_path: str | Path,
    timeout: int = 3600,
) -> Path:
    """用参考音频音色朗读 text（IndexTTS2），写出 wav，返回输出路径。"""
    from .remote_gpu import remote_ai_enabled

    if remote_ai_enabled():
        from .remote_gpu import tts_remote

        return tts_remote(text, prompt_audio, out_path)
    repo = os.environ.get("INDEXTTS_DIR", _DEFAULT_DIR)
    out_path = Path(out_path).absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    # 首次运行需从 HF 拉 w2v-bert / MaskGCT / BigVGAN，国内默认走镜像
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    # 优先直接用仓库 venv 的 python（uv run 在部分 Windows 环境不稳定）
    venv_py = None
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        p = os.path.join(repo, rel)
        if os.path.exists(p):
            venv_py = p
            break
    cmd = (
        [venv_py, "-c", _INFER_SNIPPET]
        if venv_py
        else ["uv", "run", "--no-sync", "python", "-c", _INFER_SNIPPET]
    )

    proc = subprocess.run(
        [*cmd, text, str(Path(prompt_audio).absolute()), str(out_path)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip() or (proc.stdout or "").strip()
        raise RuntimeError(
            f"IndexTTS2 推理失败(exit={proc.returncode}): {detail[-2000:]}"
        )
    if not out_path.exists():
        raise RuntimeError(f"IndexTTS2 未产出音频: {out_path}")
    return out_path
