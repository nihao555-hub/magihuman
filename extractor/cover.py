"""AI 封面设计（PRD 4.8，COV-001~007）。

生成原则：关键帧/AI 负责画面，准确中文标题由程序化排版引擎叠加（避免 AI 错字）。
MVP 实现：
    COV-001 自动挑选清晰、含人脸的关键帧（清晰度=拉普拉斯方差，人脸=Haar）
    COV-002 基于关键帧生成 3 张不同风格候选（暗角渐变/纯色底条/双色块）
    COV-003 直接取原视频帧，人物身份天然一致
    COV-004 PIL 程序化中文排版（微软雅黑，描边+阴影，无乱码）
    COV-005 支持叠加 Logo / 品牌色
    COV-007 输出 9:16 / 3:4 / 1:1 / 16:9
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
]

ASPECTS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "3:4": (1080, 1440),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
}


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


@dataclass
class Keyframe:
    index: int
    time_sec: float
    sharpness: float
    has_face: bool
    image: np.ndarray  # BGR


def pick_keyframes(
    video_path: str | Path, count: int = 3, samples: int = 36
) -> list[Keyframe]:
    """COV-001：清晰度优先 + 含人脸优先的候选帧。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, total // samples)
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    frames: list[Keyframe] = []
    for idx in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5)
        has_face = len(detector.detectMultiScale(small, 1.1, 5)) > 0
        frames.append(Keyframe(idx, idx / fps, sharp, has_face, frame))
    cap.release()
    if not frames:
        raise RuntimeError("视频中未能取到候选帧")
    frames.sort(key=lambda f: (f.has_face, f.sharpness), reverse=True)
    picked: list[Keyframe] = []
    for frame in frames:
        if all(abs(frame.time_sec - p.time_sec) > 1.0 for p in picked):
            picked.append(frame)
        if len(picked) >= count:
            break
    return picked or frames[:count]


def read_first_frame(video_path: str | Path) -> Keyframe:
    """读取视频首个可解码帧，作为 AI 封面的身份与构图参考。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("视频首帧无法解码")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5)
    has_face = len(detector.detectMultiScale(small, 1.1, 5)) > 0
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return Keyframe(0, 0.0, sharpness, has_face, frame)


def _generate_ai_cover_frame(
    first: Keyframe,
    title: str,
    out_dir: Path,
    prompt: str | None = None,
) -> tuple[np.ndarray, Path, Path]:
    """首帧作为参考图交给 gpt-image-2，只生成无文字封面底图。"""
    from .imagegen_grsai import generate_image, grsai_available

    if not grsai_available():
        raise RuntimeError("AI 封面已启用，但未配置 GRSAI_API_KEY")

    reference = out_dir / "first_frame_reference.jpg"
    Image.fromarray(cv2.cvtColor(first.image, cv2.COLOR_BGR2RGB)).save(
        reference, quality=92
    )
    generated = out_dir / "ai_cover_base.png"
    instruction = prompt or (
        "以参考视频首帧为基础，生成高点击率的竖屏短视频封面底图。"
        "必须保持同一个人物的身份、五官、发型和服装，不改变年龄与性别；"
        "人物清晰自然，表情有感染力，电影级真实摄影，背景简洁、有层次，"
        "为下方中文标题预留干净空间。"
        f"内容主题：{title}。"
        "不要生成任何文字、字母、数字、Logo、水印，不要额外增加人物，"
        "不要扭曲脸部、牙齿和手部。"
    )
    generate_image(
        instruction,
        generated,
        aspect="1024x1536",
        reference_images=[reference],
        quality="high",
        timeout=600,
    )
    image = Image.open(generated).convert("RGB")
    frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    return frame, generated, reference


def _fit_crop(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    tw, th = size
    scale = max(tw / image.width, th / image.height)
    resized = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        Image.LANCZOS,
    )
    left = (resized.width - tw) // 2
    top = max(0, (resized.height - th) // 3)  # 人脸通常偏上，取上 1/3 为中心
    return resized.crop((left, top, left + tw, top + th))


def _draw_title(
    canvas: Image.Image,
    title: str,
    subtitle: str | None,
    brand_color: str,
    style: str,
) -> None:
    """COV-004：程序化中文排版（描边+阴影，标题不交给 AI 生成）。"""
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    if style.startswith("douyin-"):
        split_at = max(3, len(title) - 3) if len(title) > 5 else len(title)
        lines = [title[:split_at], title[split_at:]]
        lines = [line for line in lines if line]
        size = max(76, width // 8)
        font = _font(size)
        line_h = int(size * 1.18)
        y = int(height * 0.63)
        boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
        max_w = max(box[2] - box[0] for box in boxes)
        if style == "douyin-banner":
            pad = 34
            draw.rounded_rectangle(
                (
                    (width - max_w) // 2 - pad,
                    y - pad,
                    (width + max_w) // 2 + pad,
                    y + len(lines) * line_h + pad // 2,
                ),
                radius=26,
                fill=(0, 0, 0, 165),
            )
        if style != "douyin-clean":
            tag_font = _font(max(32, size // 3))
            tag = "干货分享"
            tag_box = draw.textbbox((0, 0), tag, font=tag_font)
            tag_w = tag_box[2] - tag_box[0]
            tag_h = tag_box[3] - tag_box[1]
            tag_x = (width - max_w) // 2
            tag_y = y - tag_h - 42
            draw.rounded_rectangle(
                (tag_x, tag_y, tag_x + tag_w + 34, tag_y + tag_h + 22),
                radius=12,
                fill="#F04438",
            )
            draw.text(
                (tag_x + 17, tag_y + 7), tag,
                font=tag_font, fill="#FFFFFF",
            )
        for index, (text_line, box) in enumerate(zip(lines, boxes)):
            line_w = box[2] - box[0]
            x = (width - line_w) // 2
            color = "#FFD400" if index == len(lines) - 1 else "#FFFFFF"
            draw.text(
                (x + 5, y + 7), text_line, font=font,
                fill=(0, 0, 0, 210),
                stroke_width=max(6, size // 13), stroke_fill=(0, 0, 0, 210),
            )
            draw.text(
                (x, y), text_line, font=font, fill=color,
                stroke_width=max(5, size // 15), stroke_fill="#101010",
            )
            y += line_h
        if subtitle:
            sub_font = _font(max(30, size // 3))
            sub_box = draw.textbbox((0, 0), subtitle, font=sub_font)
            sub_x = (width - (sub_box[2] - sub_box[0])) // 2
            draw.text(
                (sub_x, y + 8), subtitle, font=sub_font, fill="#FFFFFF",
                stroke_width=3, stroke_fill="#101010",
            )
        return

    size = max(48, width // 9)
    font = _font(size)
    lines: list[str] = []
    line = ""
    for ch in title.strip():
        line += ch
        box = draw.textbbox((0, 0), line, font=font)
        if box[2] - box[0] > width * 0.86:
            lines.append(line[:-1])
            line = ch
    if line:
        lines.append(line)
    lines = lines[:3]

    y = int(height * (0.62 if style != "top" else 0.08))
    if style == "banner":
        band_h = len(lines) * int(size * 1.25) + size
        overlay = Image.new("RGBA", (width, band_h), (0, 0, 0, 165))
        canvas.paste(overlay, (0, y - size // 2), overlay)
    for text_line in lines:
        box = draw.textbbox((0, 0), text_line, font=font)
        x = (width - (box[2] - box[0])) // 2
        draw.text((x + 4, y + 4), text_line, font=font, fill=(0, 0, 0, 200))
        draw.text(
            (x, y), text_line, font=font, fill="#FFFFFF",
            stroke_width=max(3, size // 16), stroke_fill="#101010",
        )
        y += int(size * 1.25)
    if subtitle:
        sub_font = _font(max(30, size // 2))
        box = draw.textbbox((0, 0), subtitle, font=sub_font)
        x = (width - (box[2] - box[0])) // 2
        draw.rounded_rectangle(
            (x - 24, y + 8, x + (box[2] - box[0]) + 24, y + (box[3] - box[1]) + 28),
            radius=14, fill=brand_color,
        )
        draw.text((x, y + 12), subtitle, font=sub_font, fill="#FFFFFF")


def _stylize(image: Image.Image, style: str, brand_color: str) -> Image.Image:
    width, height = image.size
    if style.startswith("douyin-"):
        image = ImageEnhance.Contrast(image.convert("RGB")).enhance(1.10)
        image = ImageEnhance.Color(image).enhance(1.08)
        image = ImageEnhance.Sharpness(image).enhance(1.15).convert("RGBA")
        overlay = Image.new("RGBA", (width, height))
        drawer = ImageDraw.Draw(overlay)
        for i in range(int(height * 0.48), height):
            alpha = int(150 * (i - height * 0.48) / (height * 0.52))
            drawer.line([(0, i), (width, i)], fill=(0, 0, 0, alpha))
        image = Image.alpha_composite(image, overlay)
    elif style == "gradient":
        overlay = Image.new("RGBA", (width, height))
        drawer = ImageDraw.Draw(overlay)
        for i in range(height // 2, height):
            alpha = int(210 * (i - height / 2) / (height / 2))
            drawer.line([(0, i), (width, i)], fill=(0, 0, 0, alpha))
        image = Image.alpha_composite(image.convert("RGBA"), overlay)
    elif style == "frame":
        drawer = ImageDraw.Draw(image)
        border = max(10, width // 60)
        drawer.rectangle(
            (border // 2, border // 2, width - border // 2, height - border // 2),
            outline=brand_color, width=border,
        )
    return image.convert("RGBA")


def compose_cover(
    frame_bgr: np.ndarray,
    title: str,
    out_path: str | Path,
    subtitle: str | None = None,
    aspect: str = "9:16",
    style: str = "gradient",
    brand_color: str = "#E8442E",
    logo_path: str | Path | None = None,
) -> Path:
    size = ASPECTS.get(aspect, ASPECTS["9:16"])
    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    canvas = _fit_crop(image, size).convert("RGBA")
    canvas = _stylize(canvas, style, brand_color)
    _draw_title(canvas, title, subtitle, brand_color, style)
    if logo_path and Path(logo_path).exists():
        logo = Image.open(logo_path).convert("RGBA")
        logo_w = size[0] // 6
        logo = logo.resize((logo_w, round(logo.height * logo_w / logo.width)))
        canvas.paste(logo, (size[0] - logo_w - 36, 36), logo)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, quality=92)
    return out_path


def generate_covers(
    video_path: str | Path,
    title: str,
    out_dir: str | Path,
    subtitle: str | None = None,
    aspects: list[str] | None = None,
    brand_color: str = "#E8442E",
    logo_path: str | Path | None = None,
    use_first_frame: bool = False,
    ai_generate: bool = False,
    ai_prompt: str | None = None,
) -> dict:
    """COV-002：默认 3 张候选；可用首帧驱动 gpt-image-2 生成统一底图。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ai_base: Path | None = None
    reference: Path | None = None
    if ai_generate:
        first = read_first_frame(video_path)
        ai_frame, ai_base, reference = _generate_ai_cover_frame(
            first, title, out_dir, ai_prompt
        )
        keyframes = [
            Keyframe(0, 0.0, first.sharpness, first.has_face, ai_frame)
            for _ in range(3)
        ]
        engine = "gpt-image-2:first-frame-reference"
    elif use_first_frame:
        first = read_first_frame(video_path)
        keyframes = [first, first, first]
        engine = "first-frame:douyin-real"
    else:
        keyframes = pick_keyframes(video_path, count=3)
        engine = "keyframe"
    styles = (
        ["douyin-pop", "douyin-banner", "douyin-clean"]
        if use_first_frame or ai_generate
        else ["gradient", "banner", "frame"]
    )
    aspects = aspects or ["9:16"]
    produced = []
    for i, keyframe in enumerate(keyframes):
        style = styles[i % len(styles)]
        files = {}
        for aspect in aspects:
            suffix = aspect.replace(":", "x")
            path = compose_cover(
                keyframe.image, title,
                out_dir / f"cover_{i + 1}_{suffix}.jpg",
                subtitle=subtitle, aspect=aspect, style=style,
                brand_color=brand_color, logo_path=logo_path,
            )
            files[aspect] = str(path)
        produced.append({
            "candidate": i + 1,
            "style": style,
            "keyframe_time": round(keyframe.time_sec, 2),
            "has_face": keyframe.has_face,
            "files": files,
        })
    result: dict = {"engine": engine, "candidates": produced}
    if ai_base:
        result["ai_base"] = str(ai_base)
    if reference:
        result["reference_frame"] = str(reference)
    return result
