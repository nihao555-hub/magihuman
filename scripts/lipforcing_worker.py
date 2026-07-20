"""48GB GPU 上的 LipForcing 14B 异步 Worker。

部署示例：
    cd /opt/LipForcing
    pip install -e . fastapi uvicorn python-multipart
    LIPFORCING_DIR=/opt/LipForcing \
    LIPFORCING_TEXT_EMBEDS=/opt/LipForcing/weights/text_emb.pt \
    uvicorn /workspace/humen/scripts/lipforcing_worker.py:app --host 0.0.0.0 --port 8400

主应用设置 LIPFORCING_API_URL=http://<gpu-host>:8400。
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

REPO = Path(os.environ.get("LIPFORCING_DIR", "/opt/LipForcing")).absolute()
WEIGHTS = Path(
    os.environ.get("LIPFORCING_WEIGHTS", REPO / "weights")
).absolute()
JOBS_DIR = Path(
    os.environ.get("LIPFORCING_JOBS_DIR", "/tmp/lipforcing-jobs")
).absolute()
JOBS_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = int(
    os.environ.get("LIPFORCING_MAX_UPLOAD_BYTES", str(512 * 1024 * 1024))
)
EXPECTED_REVISION = os.environ.get(
    "LIPFORCING_REVISION",
    "fc864771eb347ca3ccaaef9c0b583ff6ccc9f184",
)

app = FastAPI(title="LipForcing 14B Worker")
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1)


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).absolute()


def _model_paths() -> dict[str, Path]:
    return {
        "ckpt": _path("LIPFORCING_CKPT", WEIGHTS / "lipforcing_14b.pth"),
        "vae": _path(
            "LIPFORCING_VAE",
            WEIGHTS / "Wan2.1-T2V-14B" / "Wan2.1_VAE.pth",
        ),
        "wav2vec": _path(
            "LIPFORCING_WAV2VEC",
            WEIGHTS / "wav2vec2-base-960h",
        ),
        "mask": _path("LIPFORCING_MASK", WEIGHTS / "mask.png"),
        "taehv": _path("LIPFORCING_TAEHV", WEIGHTS / "taew2_1.pth"),
    }


def _python() -> str:
    configured = os.environ.get("LIPFORCING_PYTHON")
    if configured:
        return configured
    for candidate in (
        REPO / ".venv" / "bin" / "python",
        REPO / ".venv" / "Scripts" / "python.exe",
    ):
        if candidate.exists():
            return str(candidate)
    return "python"


def _authorized(authorization: str | None) -> None:
    expected = os.environ.get("LIPFORCING_WORKER_API_KEY")
    if expected and authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="invalid API key")


def _gpu_memory_gb() -> dict[str, float] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        rows = []
        for line in proc.stdout.splitlines():
            total, free = (float(value.strip()) / 1024 for value in line.split(","))
            rows.append({"total": total, "free": free})
        return max(rows, key=lambda row: row["total"])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _git_revision() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _ffmpeg_bin() -> str:
    return os.environ.get("FFMPEG_BIN", "ffmpeg")


def _ffprobe_bin() -> str:
    configured = os.environ.get("FFPROBE_BIN")
    if configured:
        return configured
    ffmpeg = Path(_ffmpeg_bin())
    if ffmpeg.name.lower() in ("ffmpeg", "ffmpeg.exe"):
        suffix = ".exe" if ffmpeg.name.lower().endswith(".exe") else ""
        return str(ffmpeg.with_name(f"ffprobe{suffix}"))
    return "ffprobe"


def _ffmpeg_ready() -> bool:
    try:
        proc = subprocess.run(
            [_ffmpeg_bin(), "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        output = proc.stdout
        return "libx264" in output and " aac " in output
    except (OSError, subprocess.SubprocessError):
        return False


def _onnx_providers() -> list[str]:
    try:
        import onnxruntime

        return list(onnxruntime.get_available_providers())
    except ImportError:
        return []


def _validate_output(path: Path) -> None:
    if not path.exists() or path.stat().st_size < 1024:
        raise RuntimeError("inference produced no usable output")
    proc = subprocess.run(
        [
            _ffprobe_bin(),
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,avg_frame_rate",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    video = next(
        (stream for stream in streams if stream.get("codec_type") == "video"),
        None,
    )
    audio = next(
        (stream for stream in streams if stream.get("codec_type") == "audio"),
        None,
    )
    duration = float((payload.get("format") or {}).get("duration") or 0)
    if not video or not audio or duration <= 0:
        raise RuntimeError("output is missing readable video/audio streams")
    if video.get("codec_name") != "h264" or audio.get("codec_name") != "aac":
        raise RuntimeError(
            f"unexpected output codecs: video={video.get('codec_name')}, "
            f"audio={audio.get('codec_name')}"
        )


async def _save_upload(upload: UploadFile, path: Path) -> None:
    total = 0
    with path.open("wb") as target:
        while chunk := await upload.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                target.close()
                path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="upload too large")
            target.write(chunk)


def _set_job(job_id: str, **values) -> None:
    with _lock:
        _jobs.setdefault(job_id, {}).update(values)


def _run_job(
    job_id: str,
    video: Path,
    audio: Path,
    output: Path,
    num_latent_frames: int,
) -> None:
    _set_job(job_id, status="PROCESSING")
    paths = _model_paths()
    command = [
        _python(),
        "scripts/inference/inference_streaming.py",
        "--ckpt_path",
        str(paths["ckpt"]),
        "--vae_path",
        str(paths["vae"]),
        "--wav2vec_path",
        str(paths["wav2vec"]),
        "--mask_path",
        str(paths["mask"]),
        "--taehv_ckpt",
        str(paths["taehv"]),
        "--video_path",
        str(video),
        "--audio_path",
        str(audio),
        "--output_path",
        str(output),
        "--num_latent_frames",
        str(num_latent_frames),
        "--fps",
        "25",
        "--local_attn_size",
        "7",
        "--sink_size",
        "1",
        "--dtype",
        "bf16",
    ]
    text_embeds = os.environ.get("LIPFORCING_TEXT_EMBEDS")
    text_encoder = os.environ.get("LIPFORCING_TEXT_ENCODER")
    if text_embeds:
        command.extend(["--text_embeds_path", text_embeds])
    elif text_encoder:
        command.extend(["--text_encoder_path", text_encoder])
    else:
        _set_job(
            job_id,
            status="FAILED",
            error="LIPFORCING_TEXT_EMBEDS/TEXT_ENCODER is not configured",
        )
        return

    try:
        proc = subprocess.run(
            command,
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=int(os.environ.get("LIPFORCING_JOB_TIMEOUT", "7200")),
        )
        (output.parent / "inference.log").write_text(
            (proc.stdout or "") + "\n" + (proc.stderr or ""),
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "no output").strip()
            _set_job(job_id, status="FAILED", error=detail[-3000:])
            return
        # 官方脚本会捕获单样本异常并可能以 0 退出，不能只看 returncode。
        _validate_output(output)
        _set_job(
            job_id,
            status="COMPLETED",
            result_url=f"/v1/lipsync/{job_id}/result",
        )
    except Exception as exc:
        _set_job(job_id, status="FAILED", error=str(exc))


@app.get("/livez")
def livez():
    return {"status": "alive"}


@app.get("/healthz")
def healthz():
    paths = _model_paths()
    missing = [str(path) for path in paths.values() if not path.exists()]
    text_embeds = os.environ.get("LIPFORCING_TEXT_EMBEDS")
    text_encoder = os.environ.get("LIPFORCING_TEXT_ENCODER")
    text_path = Path(text_embeds or text_encoder or "")
    text_ready = bool((text_embeds or text_encoder) and text_path.exists())
    text_mode = (
        "precomputed"
        if text_embeds
        else "runtime-umt5"
        if text_encoder
        else "missing"
    )
    required_vram = 36 if text_embeds else 49
    memory = _gpu_memory_gb() or {"total": 0.0, "free": 0.0}
    revision = _git_revision()
    ffmpeg_ready = _ffmpeg_ready()
    with _lock:
        queue_size = sum(
            job.get("status") in ("PENDING", "PROCESSING")
            for job in _jobs.values()
        )
    ready = all(
        (
            not missing,
            text_ready,
            revision == EXPECTED_REVISION,
            memory["total"] >= required_vram,
            memory["free"] >= required_vram,
            ffmpeg_ready,
        )
    )
    return {
        "status": "ok" if ready else "not_ready",
        "model": "LipForcing-14B",
        "code_revision": revision,
        "expected_revision": EXPECTED_REVISION,
        "vram_total_gb": round(memory["total"], 2),
        "vram_free_gb": round(memory["free"], 2),
        "required_free_vram_gb": required_vram,
        "missing": missing,
        "text_conditioning_ready": text_ready,
        "text_conditioning_mode": text_mode,
        "ffmpeg_h264_aac_ready": ffmpeg_ready,
        "onnx_providers": _onnx_providers(),
        "mouth_only_default": True,
        "max_concurrency": 1,
        "queue_size": queue_size,
    }


@app.post("/v1/lipsync", status_code=202)
async def create_lipsync(
    video: UploadFile = File(...),
    audio: UploadFile = File(...),
    num_latent_frames: int = Form(...),
    authorization: str | None = Header(default=None),
):
    _authorized(authorization)
    if num_latent_frames < 3 or num_latent_frames % 3:
        raise HTTPException(
            status_code=422,
            detail="num_latent_frames must be a positive multiple of 3",
        )
    job_id = uuid.uuid4().hex
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True)
    video_path = job_dir / "input.mp4"
    audio_path = job_dir / "audio.wav"
    output_path = job_dir / "output.mp4"
    await _save_upload(video, video_path)
    await _save_upload(audio, audio_path)
    _set_job(job_id, id=job_id, status="PENDING", error=None)
    _executor.submit(
        _run_job,
        job_id,
        video_path,
        audio_path,
        output_path,
        num_latent_frames,
    )
    return {"id": job_id, "status": "PENDING"}


@app.get("/v1/lipsync/{job_id}")
def get_lipsync(
    job_id: str,
    authorization: str | None = Header(default=None),
):
    _authorized(authorization)
    with _lock:
        job = dict(_jobs.get(job_id, {}))
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@app.get("/v1/lipsync/{job_id}/result")
def get_result(
    job_id: str,
    authorization: str | None = Header(default=None),
):
    _authorized(authorization)
    with _lock:
        job = dict(_jobs.get(job_id, {}))
    if job.get("status") != "COMPLETED":
        raise HTTPException(status_code=409, detail="job not completed")
    output = JOBS_DIR / job_id / "output.mp4"
    if not output.exists():
        raise HTTPException(status_code=404, detail="result missing")
    return FileResponse(output, media_type="video/mp4", filename=f"{job_id}.mp4")
