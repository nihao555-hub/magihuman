"""项目流水线：状态流转 + 版本记录 + 失败恢复（PRD 第 5 节 / ACC 系列）。

状态流转：
    draft → precheck → extracting → rewriting → generating_audio →
    lipsyncing → subtitling → matching_material → generating_cover →
    exporting → ready（任一步可 failed，可从失败步骤重跑）

项目落盘为 <project_dir>/project.json；每步产物记录版本号，上游重跑后
下游产物自动标记 stale（需要重新生成），旧产物仍保留（不覆盖）。
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

STEP_ORDER = [
    "precheck",
    "extracting",
    "rewriting",
    "generating_audio",
    "lipsyncing",
    "subtitling",
    "matching_material",
    "generating_cover",
    "exporting",
]

# 原创文案入口（ENT-002）可跳过的步骤
_SKIPPABLE_WITH_OWN_SCRIPT = {"extracting", "rewriting"}


@dataclass
class StepRecord:
    name: str
    status: str = "pending"      # pending | running | done | failed | skipped | stale
    version: int = 0
    outputs: dict = field(default_factory=dict)
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


@dataclass
class Project:
    project_dir: Path
    state: str = "draft"
    tier: str = "free"
    entry: str = "link"            # link | own-script（ENT-001）
    inputs: dict = field(default_factory=dict)
    steps: dict[str, StepRecord] = field(default_factory=dict)
    authorization_confirmed: bool = False   # ACC-005 / AUD-002

    # ------------------------------------------------------------ 持久化
    @property
    def _file(self) -> Path:
        return self.project_dir / "project.json"

    def save(self) -> None:
        self.project_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "state": self.state,
            "tier": self.tier,
            "entry": self.entry,
            "inputs": self.inputs,
            "authorization_confirmed": self.authorization_confirmed,
            "steps": {k: v.__dict__ for k, v in self.steps.items()},
        }
        self._file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, project_dir: str | Path) -> "Project":
        project_dir = Path(project_dir)
        file = project_dir / "project.json"
        project = cls(project_dir=project_dir)
        if file.exists():
            data = json.loads(file.read_text(encoding="utf-8"))
            project.state = data.get("state", "draft")
            project.tier = data.get("tier", "free")
            project.entry = data.get("entry", "link")
            project.inputs = data.get("inputs", {})
            project.authorization_confirmed = data.get(
                "authorization_confirmed", False
            )
            for name, raw in data.get("steps", {}).items():
                record = StepRecord(**raw)
                # 进程被终止时 project.json 会停留在 running；再次启动必须重跑，
                # 不能把未产生输出的步骤当成已完成并跳到下游。
                if record.status == "running":
                    record.status = "failed"
                    record.error = "上次运行在本步骤中断，已自动恢复为可重试状态"
                    record.finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
                project.steps[name] = record
        return project

    # ------------------------------------------------------------ 状态
    def step(self, name: str) -> StepRecord:
        if name not in self.steps:
            self.steps[name] = StepRecord(name=name)
        return self.steps[name]

    def mark_downstream_stale(self, from_step: str) -> None:
        """上游修改后，下游产物标记为需要重新生成（PRD 第 5 节版本规则）。"""
        if from_step not in STEP_ORDER:
            return
        for name in STEP_ORDER[STEP_ORDER.index(from_step) + 1:]:
            record = self.steps.get(name)
            if record and record.status == "done":
                record.status = "stale"

    def next_step(self) -> str | None:
        for name in STEP_ORDER:
            if (
                self.entry == "own-script"
                and name in _SKIPPABLE_WITH_OWN_SCRIPT
            ):
                record = self.step(name)
                if record.status == "pending":
                    record.status = "skipped"
                continue
            record = self.step(name)
            if record.status in ("pending", "failed", "stale"):
                return name
        return None

    def run_step(self, name: str, fn, **kwargs) -> StepRecord:
        """执行单步：失败保留错误与日志，可重跑（ACC-003 / LIP-009）。"""
        record = self.step(name)
        record.status = "running"
        record.error = None
        record.started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self.state = name
        self.save()
        try:
            outputs = fn(self, **kwargs) or {}
            record.version += 1
            record.outputs = outputs
            record.status = "done"
            self.mark_downstream_stale(name)
        except Exception as exc:
            record.status = "failed"
            record.error = f"{exc}"
            (self.project_dir / f"{name}.error.log").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            self.state = "failed"
        finally:
            record.finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
            self.save()
        if record.status == "done" and self.next_step() is None:
            self.state = "ready"
            self.save()
        return record

    def summary(self) -> dict:
        return {
            "state": self.state,
            "tier": self.tier,
            "entry": self.entry,
            "next_step": self.next_step(),
            "steps": {
                name: {
                    "status": record.status,
                    "version": record.version,
                    "error": record.error,
                    "outputs": record.outputs,
                }
                for name, record in self.steps.items()
            },
        }


# -------------------------------------------------------------- 默认步骤实现

def default_steps(
    source_video: str,
    ref_audio: str | None,
    script_text: str | None,
    tts_text: str | None = None,
) -> dict:
    """返回 {步骤名: callable(project, **kw)}，可按需替换单步实现。"""

    def precheck(project: Project) -> dict:
        from .precheck import check_reference_audio, check_source_video

        video_result = check_source_video(source_video)
        results = {"video": video_result.to_dict()}
        if ref_audio:
            audio_result = check_reference_audio(ref_audio)
            results["ref_audio"] = audio_result.to_dict()
            if audio_result.blocked:
                raise RuntimeError(
                    "参考音频未通过前置校验: "
                    + "; ".join(
                        i.message for i in audio_result.items if i.level == "block"
                    )
                )
        if video_result.blocked:
            raise RuntimeError(
                "原视频未通过前置校验: "
                + "; ".join(
                    i.message for i in video_result.items if i.level == "block"
                )
            )
        return results

    def extracting(project: Project) -> dict:
        from .transcriber import transcribe

        source = project.inputs.get("transcript_audio")
        if not source:
            source_wav = project.project_dir / "source_audio_16k.wav"
            if not source_wav.exists():
                proc = subprocess.run(
                    [
                        os.environ.get("FFMPEG_BIN", "ffmpeg"),
                        "-v", "error", "-y", "-i", source_video,
                        "-vn", "-ac", "1", "-ar", "16000", str(source_wav),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1800,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"源视频音轨提取失败: {proc.stderr[-1500:]}"
                    )
            source = str(source_wav)
        transcript = transcribe(source)
        if not transcript.text.strip():
            raise RuntimeError(
                "源视频音轨未识别到有效口播；请提供带完整口播的视频/音频、"
                "原始链接或完整文案，不能用空转写继续生成"
            )
        path = project.project_dir / "extracted.txt"
        path.write_text(transcript.text, encoding="utf-8")
        return {
            "text": transcript.text,
            "file": str(path),
            "audio": str(source),
            "segments": len(transcript.segments),
        }

    def rewriting(project: Project) -> dict:
        from .rewriter import rewrite_with_engine
        from .av_align import media_duration

        base = script_text or project.steps["extracting"].outputs.get("text", "")
        instruction = project.inputs.get(
            "rewrite_instruction", "改写成更口语化、有节奏感的短视频口播"
        )
        if not base.strip():
            raise RuntimeError("没有可改写的原始文案")
        target_seconds = media_duration(source_video)
        chars_per_second = float(
            project.inputs.get("target_chars_per_second", 3.3)
        )
        max_chars = max(40, int(target_seconds * chars_per_second * 0.95))
        instruction = (
            f"{instruction}。目标画面时长为{target_seconds:.1f}秒，"
            f"最终正文（含标点）不得超过{max_chars}个字符；"
            "优先合并重复观点和删除问答寒暄，不能通过加快语速硬塞内容"
        )
        rewritten, engine = rewrite_with_engine(base, instruction)
        if len(rewritten) > int(max_chars * 1.08):
            rewritten, engine = rewrite_with_engine(
                rewritten,
                f"压缩到不超过{max_chars}个字符，只保留最重要且完整的观点",
            )
        if len(rewritten) > int(max_chars * 1.08):
            raise RuntimeError(
                f"改写正文仍超出视频时长预算：{len(rewritten)} > {max_chars} 字"
            )
        path = project.project_dir / "rewritten.txt"
        path.write_text(rewritten, encoding="utf-8")
        return {
            "text": rewritten,
            "file": str(path),
            "engine": engine,
            "target_seconds": round(target_seconds, 3),
            "max_chars": max_chars,
            "actual_chars": len(rewritten),
        }

    def generating_audio(project: Project) -> dict:
        from .tts_router import clone_speak
        from .av_align import media_duration

        if not project.authorization_confirmed:
            raise RuntimeError("未确认声音授权，不能创建克隆音色（AUD-002）")
        text = _final_text(project)
        if not text.strip():
            raise RuntimeError("配音正文为空，不能进入 TTS")
        ref = ref_audio or source_video
        wav = project.project_dir / "tts.wav"
        out, engine = clone_speak(
            text, ref, wav,
            prompt_text=project.inputs.get("ref_transcript"),
        )
        audio_seconds = media_duration(out)
        video_seconds = media_duration(source_video)
        if audio_seconds > video_seconds * 1.08:
            raise RuntimeError(
                "TTS 音频明显长于原视频："
                f"{audio_seconds:.1f}s > {video_seconds:.1f}s。"
                "需要进一步缩写文案，已禁止使用正放倒放循环补画面。"
            )
        return {
            "audio": str(out),
            "engine": engine,
            "text": text,
            "audio_seconds": round(audio_seconds, 3),
            "video_seconds": round(video_seconds, 3),
        }

    def lipsyncing(project: Project) -> dict:
        from .av_align import align_video_to_audio
        from .lipsync import lipsync

        audio = project.steps["generating_audio"].outputs["audio"]
        aligned = project.project_dir / "aligned.mp4"
        align = align_video_to_audio(source_video, audio, aligned)
        final = project.project_dir / "lipsync.mp4"
        out, engine = lipsync(aligned, audio, final)
        return {
            "video": str(out),
            "engine": engine,
            "align_strategy": align.strategy,
        }

    def subtitling(project: Project) -> dict:
        from .subtitles import burn_subtitles, generate_subtitles

        text = _final_text(project)
        audio = project.steps["generating_audio"].outputs["audio"]
        video = project.steps["lipsyncing"].outputs["video"]
        subtitle_keywords = project.inputs.get("subtitle_keywords")
        if subtitle_keywords is None:
            from .materials import extract_keywords

            palette = ["&H0000E6FF", "&H0000FF00", "&H00FFCC66"]
            subtitle_keywords = {
                word: palette[index % len(palette)]
                for index, word in enumerate(extract_keywords(text, 3))
            }
        result = generate_subtitles(
            text, audio, project.project_dir,
            style=project.inputs.get("subtitle_style", "clean"),
            keywords=subtitle_keywords,
            karaoke=project.tier == "premium"
            and project.inputs.get("karaoke", False),
        )
        burned = burn_subtitles(
            video, result["ass"], project.project_dir / "subtitled.mp4"
        )
        track = result.pop("track")
        project.inputs["_subtitle_lines"] = [
            {"start": ln.start, "end": ln.end, "text": ln.text}
            for ln in track.lines
        ]
        return {**result, "video": str(burned)}

    def matching_material(project: Project) -> dict:
        if project.tier != "premium":
            return {"skipped": "关键词配素材为高级版功能（MAT-007）"}
        from .materials import (
            compose_materials,
            extract_keywords,
            generate_missing_materials,
            match_materials,
        )
        from .subtitles import SubtitleLine

        text = _final_text(project)
        lines = [
            SubtitleLine(d["start"], d["end"], d["text"])
            for d in project.inputs.get("_subtitle_lines", [])
        ]
        keywords = project.inputs.get("material_keywords") or extract_keywords(text)
        hits = match_materials(keywords, lines)
        usable = [h for h in hits if h.asset]
        if not usable and project.inputs.get("ai_material_fallback", False):
            hits = generate_missing_materials(
                hits,
                project.project_dir / "generated_materials",
                max_generate=int(project.inputs.get("max_ai_materials", 1)),
                context=project.inputs.get("material_context") or text,
            )
            usable = [h for h in hits if h.asset]
        plan = [h.to_dict() for h in hits]
        video = project.steps["subtitling"].outputs["video"]
        if usable:
            out = compose_materials(
                video, usable, project.project_dir / "material.mp4"
            )
            return {"video": str(out), "plan": plan}
        return {"video": video, "plan": plan, "note": "素材库无命中，保持原片"}

    def generating_cover(project: Project) -> dict:
        from .cover import generate_covers

        edited_video = (
            project.steps.get("matching_material", StepRecord("x")).outputs.get("video")
            or project.steps["subtitling"].outputs["video"]
        )
        ai_cover = bool(project.inputs.get("ai_cover", False))
        use_first = bool(
            project.inputs.get("cover_first_frame", ai_cover)
        )
        video = source_video if use_first else edited_video
        title = project.inputs.get("cover_title") or _final_text(project)[:12]
        return generate_covers(
            video, title, project.project_dir / "covers",
            aspects=["9:16", "3:4"],
            use_first_frame=use_first,
            ai_generate=ai_cover,
            ai_prompt=project.inputs.get("cover_prompt"),
        )

    def exporting(project: Project) -> dict:
        from .export import export_project

        video = (
            project.steps.get("matching_material", StepRecord("x")).outputs.get("video")
            or project.steps["subtitling"].outputs["video"]
        )
        covers = [
            f
            for c in project.steps["generating_cover"].outputs.get("candidates", [])
            for f in c["files"].values()
        ]
        return export_project(
            video,
            project.project_dir / "export",
            tier=project.tier,
            subtitle_files={
                "srt": project.steps["subtitling"].outputs.get("srt", ""),
                "ass": project.steps["subtitling"].outputs.get("ass", ""),
            },
            cover_files=covers,
            script_text=_final_text(project),
        )

    def _final_text(project: Project) -> str:
        if script_text:
            return tts_text or script_text
        rewriting_step = project.steps.get("rewriting")
        if rewriting_step and rewriting_step.outputs.get("text"):
            return rewriting_step.outputs["text"]
        return project.steps["extracting"].outputs.get("text", "")

    return {
        "precheck": precheck,
        "extracting": extracting,
        "rewriting": rewriting,
        "generating_audio": generating_audio,
        "lipsyncing": lipsyncing,
        "subtitling": subtitling,
        "matching_material": matching_material,
        "generating_cover": generating_cover,
        "exporting": exporting,
    }


def run_pipeline(
    project_dir: str | Path,
    source_video: str,
    ref_audio: str | None = None,
    script_text: str | None = None,
    tts_text: str | None = None,
    tier: str = "free",
    entry: str | None = None,
    authorization_confirmed: bool = False,
    inputs: dict | None = None,
    max_steps: int | None = None,
) -> Project:
    """从上次进度继续执行流水线（ACC-001/003）。"""
    project = Project.load(project_dir)
    project.tier = tier
    project.entry = entry or ("own-script" if script_text else "link")
    project.authorization_confirmed = authorization_confirmed
    if inputs:
        project.inputs.update(inputs)
    steps = default_steps(source_video, ref_audio, script_text, tts_text)

    executed = 0
    while True:
        name = project.next_step()
        if name is None:
            break
        if max_steps is not None and executed >= max_steps:
            break
        record = project.run_step(name, steps[name])
        executed += 1
        if record.status == "failed":
            break
    return project
