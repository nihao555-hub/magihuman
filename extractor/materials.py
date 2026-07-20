"""关键词自动配素材（PRD 4.7，MAT-001~007，高级版差异化核心）。

流程：文案关键词抽取（LLM 优先，规则兜底）→ 素材匹配（用户素材库优先，
其次内置库）→ 按字幕时间轴生成映射清单（可编辑）→ ffmpeg 画中画合成。

素材库目录结构：文件名即关键词（如 咖啡.jpg、健身.mp4）；
    MATERIAL_USER_DIR     用户素材库（优先，MAT-005）
    MATERIAL_BUILTIN_DIR  内置可商用素材库
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
_VIDEO_EXT = {".mp4", ".mov", ".webm"}
_STOPWORDS = set(
    "的了是我你他她它们咱在有和就不都一也很到说要去会着看好这那什么怎么"
    "因为所以但是如果然后现在今天大家我们你们他们一个可以自己没有还是"
)
_GENERIC_TOPICS = {
    "技巧", "小技巧", "实用技巧", "方法", "干货", "经验", "分享",
    "点赞", "收藏", "点赞收藏",
}
_GENERIC_PHRASES = (
    "大家好", "今天", "给大家", "分享", "一个", "超级", "实用",
    "小技巧", "技巧", "看完", "记得", "点赞", "收藏", "我们", "马上", "开始",
)


def _ffmpeg() -> str:
    return os.environ.get("FFMPEG_BIN", "ffmpeg")


@dataclass
class MaterialHit:
    keyword: str
    start: float
    end: float
    asset: str | None          # 匹配到的素材文件；None 表示待用户补充
    source: str                # user | builtin | ai | none
    position: str = "top-right"

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def extract_keywords(text: str, max_keywords: int = 6) -> list[str]:
    """MAT-001：LLM 抽取（有 DEEPSEEK_API_KEY 时），规则兜底。"""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=api_key,
                base_url=os.environ.get(
                    "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
                ),
            )
            resp = client.chat.completions.create(
                model=os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash"),
                temperature=0.2,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "从下面口播文案中抽取最适合配画面素材的名词性关键词，"
                            f"最多 {max_keywords} 个，只输出 JSON 数组，"
                            f"不要解释：\n{text}"
                        ),
                    }
                ],
            )
            content = (resp.choices[0].message.content or "").strip()
            match = re.search(r"\[.*\]", content, re.S)
            if match:
                words = [str(w).strip() for w in json.loads(match.group())]
                return [w for w in words if 1 < len(w) <= 8][:max_keywords]
        except Exception:
            pass

    # 无云端密钥时使用 GitHub 开源 jieba TextRank/TF-IDF，优先保留具体名词。
    try:
        import jieba.analyse

        candidates = jieba.analyse.extract_tags(
            text,
            topK=max_keywords * 3,
            withWeight=False,
            allowPOS=("n", "nr", "ns", "nt", "nz", "vn", "v"),
        )
        selected = [
            word.strip()
            for word in candidates
            if 1 < len(word.strip()) <= 8
            and word.strip() not in _GENERIC_TOPICS
        ][:max_keywords]
        if selected:
            return selected
    except Exception:
        pass

    # 规则兜底：按标点和停用词切分成短语块，取 2-4 字块（比滑窗更接近真实词）
    normalized = re.sub(r"[^\u4e00-\u9fff]", "|", text)
    normalized = "".join(
        "|" if ch in _STOPWORDS else ch for ch in normalized
    )
    chunks = [c for c in normalized.split("|") if c]
    counter: dict[str, int] = {}
    for chunk in chunks:
        words = [chunk] if len(chunk) <= 4 else [chunk[:4], chunk[-4:]]
        for word in words:
            if 2 <= len(word) <= 4:
                counter[word] = counter.get(word, 0) + 1
    ranked = sorted(counter.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    picked: list[str] = []
    for word, _ in ranked:
        if any(word in p or p in word for p in picked):
            continue
        picked.append(word)
        if len(picked) >= max_keywords:
            break
    return picked


def _library_files(env_key: str) -> dict[str, Path]:
    root = os.environ.get(env_key, "")
    files: dict[str, Path] = {}
    if root and Path(root).is_dir():
        for path in Path(root).iterdir():
            if path.suffix.lower() in _IMAGE_EXT | _VIDEO_EXT:
                files[path.stem] = path
    return files


def match_materials(
    keywords: list[str],
    subtitle_lines,
    default_duration: float = 2.5,
) -> list[MaterialHit]:
    """MAT-002/003/005：素材匹配 + 按字幕时间轴对齐。"""
    user_lib = _library_files("MATERIAL_USER_DIR")
    builtin_lib = _library_files("MATERIAL_BUILTIN_DIR")
    hits: list[MaterialHit] = []
    for keyword in keywords:
        line = next(
            (ln for ln in subtitle_lines if keyword in ln.text), None
        )
        if line is None:
            continue
        offset = line.text.find(keyword) / max(1, len(line.text))
        start = line.start + (line.end - line.start) * offset
        end = min(line.end + 0.8, start + default_duration)

        asset, source = None, "none"
        user_key = next((k for k in user_lib if keyword in k or k in keyword), None)
        builtin_key = next(
            (k for k in builtin_lib if keyword in k or k in keyword), None
        )
        if user_key:
            asset, source = str(user_lib[user_key]), "user"
        elif builtin_key:
            asset, source = str(builtin_lib[builtin_key]), "builtin"
        hits.append(MaterialHit(keyword, round(start, 2), round(end, 2), asset, source))
    return hits


def generate_missing_materials(
    hits: list[MaterialHit],
    out_dir: str | Path,
    max_generate: int = 1,
    context: str | None = None,
) -> list[MaterialHit]:
    """用完整文案语义生成画中画素材；主题含糊时不猜测、不插入。"""
    from .imagegen_grsai import generate_image, grsai_available

    if not grsai_available():
        return hits
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = 0
    for index, hit in enumerate(hits, 1):
        if hit.asset or generated >= max_generate:
            continue
        remaining = context or ""
        for phrase in _GENERIC_PHRASES:
            remaining = remaining.replace(phrase, "")
        concrete_chars = re.sub(r"[^\u4e00-\u9fff]", "", remaining)
        if hit.keyword in _GENERIC_TOPICS and len(concrete_chars) < 6:
            # “分享一个小技巧”没有具体主题，强行生成只会得到随机且无关的画面。
            continue
        safe_name = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", hit.keyword).strip("_")
        path = out_dir / f"material_{index}_{safe_name or 'asset'}.png"
        prompt = (
            f"口播完整文案：{context or hit.keyword}\n"
            f"当前镜头关键词：{hit.keyword}\n"
            "生成一张与完整文案具体主题直接相关的短视频画中画素材。"
            "只表现文案明确提到的对象或场景，不要自行猜测其他技巧。"
            "主体明确、构图简洁、真实摄影质感、方形构图，"
            "不要人物大头特写，不要任何文字、字母、数字、Logo或水印。"
        )
        generate_image(
            prompt,
            path,
            aspect="1024x1024",
            quality="high",
            timeout=600,
        )
        hit.asset = str(path)
        hit.source = "ai"
        generated += 1
    return hits


_POSITIONS = {
    "top-right": "W-w-48:120",
    "top-left": "48:120",
    "mid-right": "W-w-48:(H-h)/2",
}


def compose_materials(
    video_path: str | Path,
    hits: list[MaterialHit],
    out_path: str | Path,
    scale_ratio: float = 0.32,
) -> Path:
    """MAT-003：按时间轴把素材以画中画贴入成片（带淡入淡出）。"""
    video_path = Path(video_path).absolute()
    out_path = Path(out_path).absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    usable = [h for h in hits if h.asset and Path(h.asset).exists()]
    if not usable:
        raise ValueError("没有可用素材（asset 为空或文件不存在）")

    inputs: list[str] = ["-i", str(video_path)]
    filters: list[str] = []
    last = "0:v"
    for i, hit in enumerate(usable, start=1):
        asset = Path(hit.asset)
        if asset.suffix.lower() in _IMAGE_EXT:
            inputs += ["-loop", "1", "-t", f"{hit.end - hit.start:.2f}", "-i", str(asset)]
        else:
            inputs += ["-stream_loop", "-1", "-t", f"{hit.end - hit.start:.2f}", "-i", str(asset)]
        pos = _POSITIONS.get(hit.position, _POSITIONS["top-right"])
        filters.append(
            f"[{i}:v]scale=iw*{scale_ratio}*min(1\\,1080/iw):-2,"
            f"format=rgba,fade=t=in:st=0:d=0.25:alpha=1,"
            f"fade=t=out:st={hit.end - hit.start - 0.25:.2f}:d=0.25:alpha=1,"
            f"setpts=PTS-STARTPTS+{hit.start:.2f}/TB[m{i}]"
        )
        filters.append(
            f"[{last}][m{i}]overlay={pos}:enable='between(t,{hit.start:.2f},{hit.end:.2f})'[v{i}]"
        )
        last = f"v{i}"
    cmd = [
        _ffmpeg(), "-v", "error", "-y", *inputs,
        "-filter_complex", ";".join(filters),
        "-map", f"[{last}]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-c:a", "copy", str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"素材合成失败: {proc.stderr[-1500:]}")
    return out_path


def build_material_plan(
    text: str,
    subtitle_lines,
    max_keywords: int = 6,
) -> dict:
    """MAT-001~006：输出可编辑映射清单（含来源记录）。"""
    keywords = extract_keywords(text, max_keywords)
    hits = match_materials(keywords, subtitle_lines)
    return {
        "keywords": keywords,
        "mappings": [h.to_dict() for h in hits],
        "note": "asset 为 null 的关键词需用户补充素材或忽略；素材来源已记录（MAT-006）",
    }
