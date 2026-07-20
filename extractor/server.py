"""常驻 HTTP 服务：启动时加载一次 FunASR 模型，之后每条链接仅需下载+转写。

启动:
    uvicorn extractor.server:app --host 127.0.0.1 --port 8300

TTS 默认 Fish Audio S2.1-Pro；第四步默认按 LipForcing 开源 SOTA、
Sync-3 商业精品、本机 MuseTalk 草稿的顺序选择。
"""

from __future__ import annotations

import dataclasses
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .av_align import align_video_to_audio
from .downloader import download_audio
from .lipsync import lipsync
from .rewriter import rewrite as rewrite_text
from .similarity import DEFAULT_THRESHOLD, load_sv, speaker_similarity
from .transcriber import load_model, transcribe
from .tts_router import clone_speak as clone_speak_routed

_state: dict = {}
_lock = threading.Lock()  # FunASR 模型非线程安全，串行化推理


def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = os.environ.get("EXTRACTOR_DEVICE", "cpu")
    _state["model"] = load_model(device)
    yield
    _state.clear()


app = FastAPI(title="文案提取服务", lifespan=lifespan)


class ExtractRequest(BaseModel):
    url: str
    cookies_file: str | None = None
    cookies_from_browser: str | None = None
    rewrite: str | None = None


class RewriteRequest(BaseModel):
    text: str
    instruction: str
    model: str | None = None
    versions: int = 1  # TXT-004：≥2 时返回多版本


class TtsRequest(BaseModel):
    text: str
    prompt_audio: str  # 本地路径或 https URL
    prompt_text: str | None = None
    prompt_audio_url: str | None = None  # 模力方舟优先用公网 URL
    out_path: str = "outputs/tts.wav"
    # fish-s2.1 | auto | indextts | cosyvoice | minimax | moark
    engine: str = "fish-s2.1"
    moark_model: str | None = None  # 默认 IndexTTS-2，可 CosyVoice3 / Qwen3-TTS


class SimilarityRequest(BaseModel):
    reference: str
    cloned: str
    threshold: float = DEFAULT_THRESHOLD


class LipsyncRequest(BaseModel):
    video_path: str
    audio_path: str
    out_path: str = "outputs/lipsync.mp4"
    engine: str = "auto"  # auto | lipforcing | sync3 | musetalk | latentsync
    version: str = "14b"
    bbox_shift: int = 0
    inference_steps: int = 20
    guidance_scale: float = 1.5
    align_first: bool = True  # 先按音频优先对齐时长（PRD LIP-002）


class AlignRequest(BaseModel):
    video_path: str
    audio_path: str
    out_path: str = "outputs/aligned.mp4"


class PrecheckRequest(BaseModel):
    path: str
    kind: str = "video"  # video | audio


class SubtitleRequest(BaseModel):
    text: str
    audio_path: str
    video_path: str | None = None      # 提供则同时烧录
    out_dir: str = "outputs/subtitles"
    style: str = "clean"
    keywords: dict[str, str] | None = None
    karaoke: bool = False


class CoverRequest(BaseModel):
    video_path: str
    title: str
    subtitle: str | None = None
    out_dir: str = "outputs/covers"
    aspects: list[str] = ["9:16"]
    logo_path: str | None = None


class MaterialPlanRequest(BaseModel):
    text: str
    subtitle_lines: list[dict]  # [{start,end,text}]


class ExportRequest(BaseModel):
    video_path: str
    out_dir: str = "outputs/export"
    tier: str = "free"
    aspects: list[str] = ["9:16", "3:4"]
    script_text: str | None = None
    subtitle_srt: str | None = None
    subtitle_ass: str | None = None
    watermark_text: str | None = "AI 生成"


class PipelineRequest(BaseModel):
    project_dir: str
    source_video: str
    ref_audio: str | None = None
    script_text: str | None = None      # 原创文案入口（ENT-002）
    tts_text: str | None = None
    tier: str = "free"
    authorization_confirmed: bool = False
    inputs: dict | None = None
    max_steps: int | None = None


@app.get("/healthz")
def healthz():
    from .moark import moark_available
    from .lipsync_lipforcing import lipforcing_available
    from .lipsync_sync3 import sync3_available
    from .tts_fish_sota import fish_sota_available

    return {
        "status": "ok",
        "model_loaded": "model" in _state,
        "moark_configured": moark_available(),
        "fish_s2_1_configured": fish_sota_available(),
        "lipforcing_available": lipforcing_available(),
        "sync3_configured": sync3_available(),
        "tts_engine_default": os.environ.get("TTS_ENGINE", "fish-s2.1"),
        "lipsync_engine_default": os.environ.get("LIPSYNC_ENGINE", "auto"),
    }


@app.post("/extract")
def extract(req: ExtractRequest):
    try:
        dl = download_audio(
            req.url,
            out_dir=os.environ.get("EXTRACTOR_OUT_DIR", "downloads"),
            cookies_file=req.cookies_file,
            cookies_from_browser=req.cookies_from_browser,
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"下载失败: {e}")

    with _lock:
        transcript = transcribe(dl.audio_path, model=_state["model"])

    rewritten = None
    if req.rewrite:
        try:
            rewritten = rewrite_text(transcript.text, req.rewrite)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"改写失败: {e}")

    return {
        "url": dl.webpage_url,
        "platform": dl.platform,
        "title": dl.title,
        "duration": dl.duration,
        "uploader": dl.uploader,
        "text": transcript.text,
        "segments": [dataclasses.asdict(s) for s in transcript.segments],
        "srt": transcript.to_srt(),
        "rewritten": rewritten,
    }


@app.post("/tts")
def tts(req: TtsRequest):
    try:
        out, used = clone_speak_routed(
            req.text,
            req.prompt_audio,
            req.out_path,
            prompt_text=req.prompt_text,
            prompt_audio_url=req.prompt_audio_url,
            engine=req.engine,
            moark_model=req.moark_model,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"audio_path": str(out), "engine": used}


@app.post("/similarity")
def similarity(req: SimilarityRequest):
    with _lock:
        if "sv" not in _state:
            _state["sv"] = load_sv()
        try:
            result = speaker_similarity(
                req.reference,
                req.cloned,
                sess=_state["sv"],
                threshold=req.threshold,
            )
        except FileNotFoundError as e:
            raise HTTPException(status_code=422, detail=str(e))
    return result.to_dict()


@app.post("/align")
def align_endpoint(req: AlignRequest):
    try:
        result = align_video_to_audio(req.video_path, req.audio_path, req.out_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    return result.to_dict()


@app.post("/lipsync")
def lipsync_endpoint(req: LipsyncRequest):
    video_in = req.video_path
    align_info = None
    if req.align_first:
        try:
            aligned = align_video_to_audio(
                req.video_path,
                req.audio_path,
                str(Path(req.out_path).with_suffix("")) + ".aligned.mp4",
            )
            video_in = str(aligned.out_path)
            align_info = aligned.to_dict()
        except (FileNotFoundError, RuntimeError) as e:
            raise HTTPException(status_code=422, detail=f"时长对齐失败: {e}")
    try:
        out, used = lipsync(
            video_in,
            req.audio_path,
            req.out_path,
            engine=req.engine,
            version=req.version,
            bbox_shift=req.bbox_shift,
            inference_steps=req.inference_steps,
            guidance_scale=req.guidance_scale,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {
        "video_path": str(out),
        "engine": used,
        "version": req.version,
        "align": align_info,
    }


@app.post("/rewrite")
def rewrite(req: RewriteRequest):
    try:
        if req.versions >= 2:
            from .rewriter import rewrite_versions

            return {
                "versions": rewrite_versions(
                    req.text, req.instruction, n=req.versions, model=req.model
                )
            }
        return {"rewritten": rewrite_text(req.text, req.instruction, model=req.model)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"改写失败: {e}")


@app.get("/hardware")
def hardware():
    """HW-001~006：显存识别与各步骤本地/云端适配计划。"""
    from .hardware import plan_steps

    return plan_steps().to_dict()


@app.post("/precheck")
def precheck_endpoint(req: PrecheckRequest):
    """PRE-001~005：上传素材前置校验。"""
    from .precheck import check_reference_audio, check_source_video

    try:
        result = (
            check_source_video(req.path)
            if req.kind == "video"
            else check_reference_audio(req.path)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return result.to_dict()


@app.post("/subtitles")
def subtitles_endpoint(req: SubtitleRequest):
    """SUB 系列：强制对齐 + SRT/ASS +（可选）烧录。"""
    from .subtitles import burn_subtitles, generate_subtitles

    try:
        result = generate_subtitles(
            req.text, req.audio_path, req.out_dir,
            style=req.style, keywords=req.keywords, karaoke=req.karaoke,
        )
        track = result.pop("track")
        result["lines_detail"] = [
            {"start": ln.start, "end": ln.end, "text": ln.text}
            for ln in track.lines
        ]
        if req.video_path:
            burned = burn_subtitles(
                req.video_path, result["ass"],
                str(Path(req.out_dir) / "subtitled.mp4"),
            )
            result["video"] = str(burned)
    except FileNotFoundError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return result


@app.post("/cover")
def cover_endpoint(req: CoverRequest):
    """COV 系列：关键帧候选 + 程序化中文排版封面。"""
    from .cover import generate_covers

    try:
        return generate_covers(
            req.video_path, req.title, req.out_dir,
            subtitle=req.subtitle, aspects=req.aspects,
            logo_path=req.logo_path,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/materials/plan")
def materials_plan(req: MaterialPlanRequest):
    """MAT-001~006：关键词-素材映射清单（高级版）。"""
    from .materials import build_material_plan
    from .subtitles import SubtitleLine

    lines = [
        SubtitleLine(d["start"], d["end"], d["text"]) for d in req.subtitle_lines
    ]
    try:
        return build_material_plan(req.text, lines)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/export")
def export_endpoint(req: ExportRequest):
    """EXP 系列：双画幅导出 + 时长分层 + 最终质检。"""
    from .export import TierLimitError, export_project

    subtitle_files = {}
    if req.subtitle_srt:
        subtitle_files["srt"] = req.subtitle_srt
    if req.subtitle_ass:
        subtitle_files["ass"] = req.subtitle_ass
    try:
        return export_project(
            req.video_path, req.out_dir,
            tier=req.tier, aspects=req.aspects,
            subtitle_files=subtitle_files or None,
            script_text=req.script_text,
            watermark_text=req.watermark_text,
        )
    except TierLimitError as e:
        raise HTTPException(status_code=402, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/pipeline/run")
def pipeline_run(req: PipelineRequest):
    """七步流水线：断点续跑 + 失败恢复（ACC-001/003）。"""
    from .pipeline import run_pipeline

    try:
        project = run_pipeline(
            req.project_dir,
            req.source_video,
            ref_audio=req.ref_audio,
            script_text=req.script_text,
            tts_text=req.tts_text,
            tier=req.tier,
            authorization_confirmed=req.authorization_confirmed,
            inputs=req.inputs,
            max_steps=req.max_steps,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return project.summary()


@app.get("/pipeline/status")
def pipeline_status(project_dir: str):
    from .pipeline import Project

    return Project.load(project_dir).summary()
