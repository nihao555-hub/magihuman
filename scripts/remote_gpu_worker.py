"""RTX 4090 单机模型任务：ASR、改写、TTS 与中文强制对齐。

此文件由本地 SSH 客户端上传到服务器，不在 Web 端暴露端口。
每个任务单独启动进程，完成后释放显存，适合 24GB 显存串行流水线。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


def _write_json(path: str, payload: dict) -> None:
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def run_asr(args: argparse.Namespace) -> None:
    import librosa
    import sys
    import torch
    import types

    # qwen-asr imports its multilingual forced-aligner unconditionally. ASR
    # itself does not need that optional component (or its 20+ MB nagisa wheel).
    aligner_module = types.ModuleType("qwen_asr.inference.qwen3_forced_aligner")

    class DisabledForcedAligner:
        pass

    aligner_module.Qwen3ForcedAligner = DisabledForcedAligner
    sys.modules[aligner_module.__name__] = aligner_module

    from qwen_asr import Qwen3ASRModel

    model_id = os.environ.get(
        "REMOTE_ASR_MODEL", "Qwen/Qwen3-ASR-0.6B"
    )
    model = Qwen3ASRModel.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=1,
        max_new_tokens=2048,
    )
    result = model.transcribe(audio=args.audio, language="Chinese")
    text = result[0].text.strip()
    duration = float(librosa.get_duration(path=args.audio))
    _write_json(
        args.output,
        {
            "text": text,
            "segments": [{"start": 0.0, "end": duration, "text": text}],
            "model": model_id,
        },
    )


def run_rewrite(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    text = payload["text"]
    instruction = payload["instruction"]
    model_id = os.environ.get("REMOTE_REWRITE_MODEL", "Qwen/Qwen3-4B")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    messages = [
        {
            "role": "system",
            "content": (
                "你是短视频口播文案改写专家。保留原文事实与核心观点，"
                "去掉重复、口头禅和无效对话，只输出自然流畅的中文口播正文，"
                "不要输出标题、解释或Markdown。"
            ),
        },
        {
            "role": "user",
            "content": f"改写要求：{instruction}\n\n原始转写：\n{text}",
        },
    ]
    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    max_tokens = min(1600, max(256, int(len(text) * 1.4)))
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            repetition_penalty=1.08,
        )
    output = tokenizer.decode(
        generated[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()
    output = re.sub(r"(?s)<think>.*?</think>", "", output).strip()
    if len(output) < 20:
        raise RuntimeError("远端改写模型返回内容异常过短")
    _write_json(args.output, {"text": output, "model": model_id})


def run_align(args: argparse.Namespace) -> None:
    from funasr import AutoModel

    text = Path(args.text).read_text(encoding="utf-8")
    model = AutoModel(
        model=os.environ.get("SUBTITLE_FUNASR_MODEL", "fa-zh"),
        device="cuda:0",
        disable_update=True,
    )
    result = model.generate(
        input=(args.audio, text),
        data_type=("sound", "text"),
    )
    stamps = result[0].get("timestamp") if result else None
    if not stamps:
        raise RuntimeError("FunASR fa-zh 未返回时间戳")
    _write_json(args.output, {"timestamp": stamps, "model": "funasr:fa-zh"})


def run_tts(args: argparse.Namespace) -> None:
    import sys

    repo = Path(os.environ.get("INDEXTTS_DIR", "/root/index-tts"))
    sys.path.insert(0, str(repo))
    os.chdir(repo)

    import indextts.infer_v2 as infer_v2

    class NoQwenEmotion:
        def __init__(self, model_dir):
            pass

        def inference(self, text):
            raise RuntimeError("QwenEmotion disabled")

    infer_v2.QwenEmotion = NoQwenEmotion
    text = Path(args.text).read_text(encoding="utf-8")
    tts = infer_v2.IndexTTS2(
        cfg_path=str(repo / "checkpoints" / "config.yaml"),
        model_dir=str(repo / "checkpoints"),
        use_fp16=True,
        use_cuda_kernel=False,
        use_deepspeed=False,
    )
    tts.infer(
        spk_audio_prompt=args.prompt_audio,
        text=text,
        output_path=args.output,
        verbose=True,
    )
    if not Path(args.output).exists():
        raise RuntimeError("IndexTTS2 未生成音频")


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="task", required=True)

    asr = subparsers.add_parser("asr")
    asr.add_argument("--audio", required=True)
    asr.add_argument("--output", required=True)

    rewrite = subparsers.add_parser("rewrite")
    rewrite.add_argument("--input", required=True)
    rewrite.add_argument("--output", required=True)

    align = subparsers.add_parser("align")
    align.add_argument("--audio", required=True)
    align.add_argument("--text", required=True)
    align.add_argument("--output", required=True)

    tts = subparsers.add_parser("tts")
    tts.add_argument("--text", required=True)
    tts.add_argument("--prompt-audio", required=True)
    tts.add_argument("--output", required=True)

    args = parser.parse_args()
    {
        "asr": run_asr,
        "rewrite": run_rewrite,
        "align": run_align,
        "tts": run_tts,
    }[args.task](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
