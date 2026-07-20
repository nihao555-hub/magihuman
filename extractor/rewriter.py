"""文案改写：DeepSeek API（OpenAI 兼容），支持用户自定义改写要求。

API Key 通过环境变量 DEEPSEEK_API_KEY 提供，不落盘、不写入代码。
备选供应商（如通义千问）可通过 base_url/model 参数切换。
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"

SYSTEM_PROMPT = (
    "你是短视频口播文案改写专家。根据用户的改写要求，把给定的口播文案改写成"
    "适合口播录制的新文案：保留核心信息与叙事结构，输出口语化、有节奏感的中文，"
    "不要输出任何解释、标题或 markdown 标记，只输出改写后的正文。"
)


def _rewrite_cloud(
    text: str,
    instruction: str,
    api_key: str,
    base_url: str | None,
    model: str | None,
    temperature: float,
) -> str:
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url=base_url or os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
    )
    resp = client.chat.completions.create(
        model=model or os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL),
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"改写要求：{instruction}\n\n原始文案：\n{text}",
            },
        ],
    )
    content = resp.choices[0].message.content
    if not content:
        raise RuntimeError("改写失败：模型返回为空")
    return content.strip()


@lru_cache(maxsize=1)
def _load_local_model():
    """加载轻量开源中文模型；首次会缓存到 Hugging Face 本地目录。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = os.environ.get("LOCAL_REWRITE_MODEL", "Qwen/Qwen3-0.6B")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
    )
    model.eval()
    return tokenizer, model, model_id


def _rewrite_local(text: str, instruction: str) -> str:
    import torch

    tokenizer, model, _ = _load_local_model()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"改写要求：{instruction}\n"
                "必须保留原文事实、数字和核心观点；保持原文信息量，"
                "不要凭空补充案例；只输出改写正文。\n\n"
                f"原始文案：\n{text}"
            ),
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
    inputs = tokenizer(prompt, return_tensors="pt")
    max_new_tokens = min(1200, max(256, int(len(text) * 1.6)))
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
        )
    output = tokenizer.decode(
        generated[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()
    output = re.sub(r"(?s)<think>.*?</think>", "", output).strip()
    if len(output) < max(20, len(text) // 3):
        raise RuntimeError("本地改写模型返回内容异常过短")
    return output


def _rewrite_rules(text: str) -> str:
    """模型不可用时保底清理口头禅，不改变原始事实。"""
    cleaned = re.sub(r"\s+", "", text)
    cleaned = re.sub(r"(嗯+|呃+|额+|啊+)([，。！？]?)", "", cleaned)
    cleaned = re.sub(r"(就是){2,}", "就是", cleaned)
    cleaned = re.sub(r"([，。！？])\1+", r"\1", cleaned)
    return cleaned.strip("， ") or text.strip()


def rewrite_with_engine(
    text: str,
    instruction: str,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    temperature: float = 1.3,
) -> tuple[str, str]:
    """云端 DeepSeek 优先；无密钥时使用本地 Qwen，最终规则保底。"""
    from .remote_gpu import remote_ai_enabled

    if remote_ai_enabled():
        from .remote_gpu import rewrite_remote

        return rewrite_remote(text, instruction)
    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    if api_key:
        return (
            _rewrite_cloud(
                text, instruction, api_key, base_url, model, temperature
            ),
            f"deepseek:{model or os.environ.get('DEEPSEEK_MODEL', DEFAULT_MODEL)}",
        )
    try:
        rewritten = _rewrite_local(text, instruction)
        return rewritten, f"local:{_load_local_model()[2]}"
    except Exception:
        if os.environ.get("LOCAL_REWRITE_REQUIRED", "").lower() in (
            "1", "true", "yes", "on",
        ):
            raise
        return _rewrite_rules(text), "local-rules"


def rewrite(
    text: str,
    instruction: str,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    temperature: float = 1.3,
) -> str:
    """按用户要求改写，兼容原有仅返回正文的调用。"""
    return rewrite_with_engine(
        text,
        instruction,
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
    )[0]


def rewrite_versions(
    text: str,
    instruction: str,
    n: int = 2,
    **kwargs,
) -> list[str]:
    """TXT-004：一次返回至少 2 个可比较版本（不同温度采样去重）。"""
    versions: list[str] = []
    for i in range(max(2, n)):
        result = rewrite(
            text,
            instruction + f"（第 {i + 1} 版，与其他版本措辞和开头明显不同）",
            temperature=1.1 + 0.25 * i,
            **kwargs,
        )
        if result not in versions:
            versions.append(result)
    return versions
