"""字幕识别与生成（PRD 4.6，SUB-001~007、SUB-101/102）。

对齐引擎：GitHub 高 Star 开源项目 modelscope/FunASR 的 fa-zh 中文强制对齐模型。
已知最终文案 + 目标语音时不重复用 ASR 猜文案；可通过
SUBTITLE_REQUIRE_FORCED_ALIGN=1 禁止比例时间轴降级，确保验收使用了真实模型。

输出：SRT / ASS（含样式模板、关键词高亮、逐词卡拉OK 高级样式）/ 烧录视频。
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

_SENT_SPLIT = re.compile(r"([。！？!?；;…]+)")
_PUNCT_ONLY = re.compile(r"^[\s。！？!?；;…，,、：:\u3000]+$")
MAX_LINE_CHARS = 16
_ALIGNER = None


def _ffmpeg() -> str:
    return os.environ.get("FFMPEG_BIN", "ffmpeg")


def _ffprobe() -> str:
    ff = _ffmpeg()
    name = Path(ff).name.lower()
    if name in ("ffmpeg", "ffmpeg.exe"):
        return str(Path(ff).with_name("ffprobe" + (".exe" if name.endswith(".exe") else "")))
    return "ffprobe"


def _audio_duration(path: Path) -> float:
    proc = subprocess.run(
        [
            _ffprobe(), "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return float(proc.stdout.strip())


@dataclass
class SubtitleLine:
    start: float
    end: float
    text: str
    # 每字符 (start, end)，卡拉OK 用；无强制对齐时为均匀插值
    char_times: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class SubtitleTrack:
    lines: list[SubtitleLine]
    aligned_by: str  # forced-align | proportional

    def to_srt(self) -> str:
        out = []
        for i, ln in enumerate(self.lines, 1):
            out += [str(i), f"{_srt_ts(ln.start)} --> {_srt_ts(ln.end)}", ln.text, ""]
        return "\n".join(out)


def _srt_ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ass_ts(sec: float) -> str:
    cs = int(round(sec * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6_000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def split_lines(text: str, max_chars: int = MAX_LINE_CHARS) -> list[str]:
    """按句读切分，再限制单行长度（SUB-002 断句基础）。"""
    parts: list[str] = []
    pieces = [p for p in _SENT_SPLIT.split(text) if p]
    buffer = ""
    for piece in pieces:
        if _SENT_SPLIT.fullmatch(piece):
            buffer += piece
            parts.append(buffer)
            buffer = ""
        else:
            buffer += piece
    if buffer.strip():
        parts.append(buffer)

    lines: list[str] = []
    for part in parts:
        clean = part.strip()
        if not clean or _PUNCT_ONLY.match(clean):
            continue
        while len(clean) > max_chars:
            cut = max(
                (clean.rfind(ch, 4, max_chars + 1) for ch in "，、,："),
                default=-1,
            )
            if cut < 4:
                cut = max_chars - 1
            lines.append(clean[: cut + 1].strip("，、,： "))
            clean = clean[cut + 1:]
        if clean.strip("。！？!?；;…，、,： "):
            lines.append(clean)
    return [ln.rstrip("。！？!?；;…") for ln in lines if ln.strip()]


def _weight(ch: str) -> float:
    if _PUNCT_ONLY.match(ch):
        return 0.35
    if ch.isascii():
        return 0.55
    return 1.0


def _forced_char_times(text: str, audio_path: Path) -> list[tuple[float, float]] | None:
    """FunASR fa-zh 强制对齐：返回逐字符 (start,end) 秒；失败返回 None。"""
    global _ALIGNER
    try:
        from .remote_gpu import remote_ai_enabled

        if remote_ai_enabled():
            from .remote_gpu import align_remote

            return align_remote(text, audio_path)
        from funasr import AutoModel

        if _ALIGNER is None:
            _ALIGNER = AutoModel(
                model=os.environ.get("SUBTITLE_FUNASR_MODEL", "fa-zh"),
                disable_update=True,
            )
        res = _ALIGNER.generate(
            input=(str(audio_path), text),
            data_type=("sound", "text"),
        )
        stamps = res[0].get("timestamp")
        if not stamps:
            return None
        return [(s / 1000.0, e / 1000.0) for s, e in stamps]
    except Exception:
        return None


def align_text_to_audio(
    text: str,
    audio_path: str | Path,
    use_forced_align: bool = True,
) -> SubtitleTrack:
    """SUB-001：根据最终文案与目标语音生成时间轴。"""
    audio_path = Path(audio_path)
    duration = _audio_duration(audio_path)
    lines = split_lines(text)
    if not lines:
        raise ValueError("文案为空，无法生成字幕")

    plain = "".join(lines)
    char_times = (
        _forced_char_times(plain, audio_path) if use_forced_align else None
    )
    aligned_by = "funasr:fa-zh"
    if not char_times or len(char_times) < len(plain) * 0.6:
        if os.environ.get("SUBTITLE_REQUIRE_FORCED_ALIGN", "").lower() in (
            "1", "true", "yes", "on",
        ):
            raise RuntimeError(
                "FunASR fa-zh 未返回足够的逐字时间戳，已禁止比例时间轴降级"
            )
        aligned_by = "proportional"
        weights = [_weight(c) for c in plain]
        total = sum(weights) or 1.0
        char_times = []
        t = 0.0
        for w in weights:
            dt = duration * w / total
            char_times.append((t, t + dt))
            t += dt
    # 数量对不齐时截断/外推
    while len(char_times) < len(plain):
        last = char_times[-1]
        char_times.append((last[1], min(duration, last[1] + 0.2)))

    track_lines: list[SubtitleLine] = []
    cursor = 0
    for line in lines:
        n = len(line)
        seg = char_times[cursor: cursor + n]
        cursor += n
        if not seg:
            continue
        start = max(0.0, seg[0][0] - 0.05)
        end = min(duration, seg[-1][1] + 0.15)
        track_lines.append(SubtitleLine(start, end, line, seg))
    # 相邻行防重叠
    for prev, cur in zip(track_lines, track_lines[1:]):
        if cur.start < prev.end:
            mid = (prev.end + cur.start) / 2
            prev.end = cur.start = round(mid, 3)
    return SubtitleTrack(track_lines, aligned_by)


# ---------------------------------------------------------------- ASS 样式
STYLE_TEMPLATES: dict[str, dict] = {
    # SUB-003：字体、字号、描边、阴影、颜色、位置可配置
    "clean": dict(font="Microsoft YaHei", size=64, primary="&H00FFFFFF",
                  outline_color="&H00000000", outline=3, shadow=0,
                  margin_v=170, bold=1),
    "bold-yellow": dict(font="Microsoft YaHei", size=70, primary="&H0000E6FF",
                        outline_color="&H00000000", outline=4, shadow=1,
                        margin_v=170, bold=1),
    "white-box": dict(font="Microsoft YaHei", size=60, primary="&H00FFFFFF",
                      outline_color="&H96000000", outline=6, shadow=0,
                      margin_v=150, bold=0),
    # SUB-101 高级样式（逐词卡拉OK 在 karaoke=True 时生效）
    "karaoke-pop": dict(font="Microsoft YaHei", size=68, primary="&H00FFFFFF",
                        secondary="&H0000E6FF", outline_color="&H00000000",
                        outline=4, shadow=0, margin_v=180, bold=1),
}


def _ass_color(color: str) -> str:
    return color if color.startswith("&H") else "&H00FFFFFF"


def to_ass(
    track: SubtitleTrack,
    style: str = "clean",
    play_res: tuple[int, int] = (1080, 1920),
    keywords: dict[str, str] | None = None,
    karaoke: bool = False,
) -> str:
    """SUB-003/005/101/102：样式模板 + 关键词高亮/放大 + 逐字卡拉OK。"""
    cfg = STYLE_TEMPLATES.get(style, STYLE_TEMPLATES["clean"])
    keywords = keywords or {}
    width, height = play_res
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{cfg['font']},{cfg['size']},{_ass_color(cfg['primary'])},{_ass_color(cfg.get('secondary', '&H000000FF'))},{_ass_color(cfg['outline_color'])},&H64000000,{cfg.get('bold', 0)},0,0,0,100,100,0,0,1,{cfg['outline']},{cfg['shadow']},2,60,60,{cfg['margin_v']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for line in track.lines:
        text = line.text
        if karaoke and line.char_times:
            chunks = []
            for ch, (s, e) in zip(text, line.char_times):
                dur_cs = max(1, int(round((e - s) * 100)))
                chunks.append(f"{{\\k{dur_cs}}}{_deco(ch, keywords)}")
            body = "".join(chunks)
        else:
            body = _deco_line(text, keywords)
        events.append(
            f"Dialogue: 0,{_ass_ts(line.start)},{_ass_ts(line.end)},Main,,0,0,0,,{body}"
        )
    return header + "\n".join(events) + "\n"


def _deco(ch: str, keywords: dict[str, str]) -> str:
    return ch


def _deco_line(text: str, keywords: dict[str, str]) -> str:
    """关键词高亮：命中词加颜色与放大（SUB-005 / SUB-102）。"""
    result = text
    for word, color in keywords.items():
        if not word or word not in result:
            continue
        colored = (
            f"{{\\c{_ass_color(color)}\\fscx112\\fscy112}}{word}"
            f"{{\\c\\fscx100\\fscy100}}"
        )
        result = result.replace(word, colored)
    return result


def check_overflow(
    track: SubtitleTrack, max_chars: int = MAX_LINE_CHARS + 4
) -> list[dict]:
    """SUB-004：超长行清单（烧录前拦截）。"""
    issues = []
    for i, line in enumerate(track.lines):
        if len(line.text) > max_chars:
            issues.append({"index": i, "text": line.text, "reason": "单行过长，可能溢出"})
        if line.end - line.start < 0.3:
            issues.append({"index": i, "text": line.text, "reason": "显示时间过短"})
    return issues


def burn_subtitles(
    video_path: str | Path,
    ass_path: str | Path,
    out_path: str | Path,
) -> Path:
    """把 ASS 烧录进视频（libass）。"""
    video_path = Path(video_path).absolute()
    ass_path = Path(ass_path).absolute()
    out_path = Path(out_path).absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Windows 路径给 subtitles 滤镜需要转义盘符冒号
    ass_arg = str(ass_path).replace("\\", "/").replace(":", r"\:")
    proc = subprocess.run(
        [
            _ffmpeg(), "-v", "error", "-y", "-i", str(video_path),
            "-vf", f"ass='{ass_arg}'",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-c:a", "copy", str(out_path),
        ],
        capture_output=True, text=True, timeout=1800,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"字幕烧录失败: {proc.stderr[-1500:]}")
    return out_path


def generate_subtitles(
    text: str,
    audio_path: str | Path,
    out_dir: str | Path,
    base_name: str = "subtitle",
    style: str = "clean",
    keywords: dict[str, str] | None = None,
    karaoke: bool = False,
    play_res: tuple[int, int] = (1080, 1920),
    use_forced_align: bool = True,
) -> dict:
    """一步产出 SRT + ASS（SUB-006），返回文件路径与告警。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    track = align_text_to_audio(text, audio_path, use_forced_align)
    srt_path = out_dir / f"{base_name}.srt"
    ass_path = out_dir / f"{base_name}.ass"
    srt_path.write_text(track.to_srt(), encoding="utf-8")
    ass_path.write_text(
        to_ass(track, style=style, play_res=play_res,
               keywords=keywords, karaoke=karaoke),
        encoding="utf-8",
    )
    return {
        "srt": str(srt_path),
        "ass": str(ass_path),
        "aligned_by": track.aligned_by,
        "lines": len(track.lines),
        "overflow": check_overflow(track),
        "track": track,
    }
