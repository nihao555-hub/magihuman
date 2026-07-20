"""原视频对口型：本地 LatentSync 1.6（旧本地画质降级）。

官方：https://github.com/bytedance/LatentSync
- 1.6：512×512，画质最高，约需 18GB VRAM
- 1.5：中文视频更好、门槛更低（约 8GB），LATENTSYNC_VERSION=1.5

依赖独立虚拟环境（与主环境隔离）：
    LATENTSYNC_DIR  仓库路径（默认 ~/LatentSync，内含 .venv、checkpoints/）

安装摘要：
    git clone https://github.com/bytedance/LatentSync.git ~/LatentSync
    cd ~/LatentSync && source setup_env.sh
    # 或手动下载 ByteDance/LatentSync-1.6 → checkpoints/latentsync_unet.pt
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
import uuid
from pathlib import Path

_DEFAULT_DIR = os.path.expanduser("~/LatentSync")


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def latentsync_remote_available() -> bool:
    """SSH 远端推理所需配置是否齐全。"""
    return _truthy(os.environ.get("LATENTSYNC_REMOTE")) and all(
        os.environ.get(key)
        for key in (
            "REMOTE_SSH_HOST",
            "REMOTE_SSH_USER",
            "REMOTE_SSH_PASSWORD",
        )
    )


def latentsync_local_available() -> bool:
    repo = os.environ.get("LATENTSYNC_DIR", _DEFAULT_DIR)
    return (
        os.path.isdir(repo)
        and os.path.exists(os.path.join(repo, "checkpoints", "latentsync_unet.pt"))
    )


def latentsync_available() -> bool:
    return latentsync_remote_available() or latentsync_local_available()


def _python(repo: str) -> str:
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python", "venv/bin/python"):
        p = os.path.join(repo, rel)
        if os.path.exists(p):
            return p
    # 回退：当前 python（用户需自行保证依赖）
    import sys

    return sys.executable


def _unet_config(version: str) -> str:
    if version in ("1.6", "v1.6", "512"):
        return "configs/unet/stage2_512.yaml"
    return "configs/unet/stage2.yaml"


def _run_ssh(client, command: str, timeout: int) -> tuple[str, str]:
    """执行远端命令并持续排空输出，避免长推理日志撑满 SSH 缓冲区。"""
    transport = client.get_transport()
    if transport is None:
        raise RuntimeError("SSH transport 未建立")
    channel = transport.open_session()
    channel.exec_command(command)
    stdout: list[str] = []
    stderr: list[str] = []
    deadline = time.monotonic() + timeout
    while True:
        while channel.recv_ready():
            stdout.append(channel.recv(65536).decode("utf-8", "replace"))
        while channel.recv_stderr_ready():
            stderr.append(channel.recv_stderr(65536).decode("utf-8", "replace"))
        if channel.exit_status_ready():
            while channel.recv_ready():
                stdout.append(channel.recv(65536).decode("utf-8", "replace"))
            while channel.recv_stderr_ready():
                stderr.append(channel.recv_stderr(65536).decode("utf-8", "replace"))
            break
        if time.monotonic() >= deadline:
            channel.close()
            raise TimeoutError(f"LatentSync 远端推理超时（{timeout}s）")
        time.sleep(0.2)
    code = channel.recv_exit_status()
    out_text = "".join(stdout)
    err_text = "".join(stderr)
    if code != 0:
        detail = (err_text or out_text)[-4000:]
        raise RuntimeError(f"LatentSync 远端推理失败(exit={code}): {detail}")
    return out_text, err_text


def _remote_inference(
    video_path: Path,
    audio_path: Path,
    out_path: Path,
    version: str,
    inference_steps: int,
    guidance_scale: float,
    timeout: int,
) -> Path:
    """通过 SFTP 上传输入，在 RTX 4090 上推理，再下载结果。"""
    try:
        import paramiko
    except ImportError as exc:
        raise RuntimeError("远端 LatentSync 需要 paramiko：pip install paramiko") from exc

    repo = os.environ.get("LATENTSYNC_REMOTE_DIR", "/root/LatentSync").rstrip("/")
    remote_python = os.environ.get(
        "LATENTSYNC_REMOTE_PYTHON", f"{repo}/.venv/bin/python"
    )
    host = os.environ["REMOTE_SSH_HOST"]
    port = int(os.environ.get("REMOTE_SSH_PORT", "22"))
    user = os.environ["REMOTE_SSH_USER"]
    password = os.environ["REMOTE_SSH_PASSWORD"]
    job_id = f"humen_{uuid.uuid4().hex}"
    job_dir = f"{repo}/remote_jobs/{job_id}"
    remote_video = f"{job_dir}/input{video_path.suffix.lower() or '.mp4'}"
    remote_audio = f"{job_dir}/audio{audio_path.suffix.lower() or '.wav'}"
    remote_output = f"{job_dir}/output.mp4"
    remote_temp = f"{job_dir}/temp"

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    part_path = out_path.with_suffix(out_path.suffix + ".part")
    try:
        client.connect(
            hostname=host,
            port=port,
            username=user,
            password=password,
            timeout=30,
            look_for_keys=False,
            allow_agent=False,
        )
        _run_ssh(
            client,
            f"mkdir -p {shlex.quote(job_dir)} {shlex.quote(remote_temp)}",
            timeout=30,
        )
        with client.open_sftp() as sftp:
            sftp.put(str(video_path), remote_video)
            sftp.put(str(audio_path), remote_audio)

        command = " ".join(
            [
                "cd",
                shlex.quote(repo),
                "&&",
                shlex.quote(remote_python),
                "-m",
                "scripts.inference",
                "--unet_config_path",
                shlex.quote(_unet_config(version)),
                "--inference_ckpt_path",
                "checkpoints/latentsync_unet.pt",
                "--inference_steps",
                str(inference_steps),
                "--guidance_scale",
                str(guidance_scale),
                "--enable_deepcache",
                "--temp_dir",
                shlex.quote(remote_temp),
                "--video_path",
                shlex.quote(remote_video),
                "--audio_path",
                shlex.quote(remote_audio),
                "--video_out_path",
                shlex.quote(remote_output),
            ]
        )
        _run_ssh(client, command, timeout=timeout)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if part_path.exists():
            part_path.unlink()
        with client.open_sftp() as sftp:
            sftp.get(remote_output, str(part_path))
        if not part_path.exists() or part_path.stat().st_size < 100_000:
            raise RuntimeError("LatentSync 远端结果缺失或文件异常过小")
        part_path.replace(out_path)
        return out_path
    finally:
        if part_path.exists():
            part_path.unlink()
        try:
            if client.get_transport() and client.get_transport().is_active():
                _run_ssh(
                    client,
                    f"rm -rf -- {shlex.quote(job_dir)}",
                    timeout=30,
                )
        except Exception:
            pass
        client.close()


def lipsync_latentsync(
    video_path: str | Path,
    audio_path: str | Path,
    out_path: str | Path,
    version: str | None = None,
    inference_steps: int = 20,
    guidance_scale: float = 1.5,
    timeout: int = 7200,
) -> Path:
    """用 LatentSync 让原视频口型对齐驱动音频。"""
    version = version or os.environ.get("LATENTSYNC_VERSION", "1.6")
    video_path = Path(video_path).absolute()
    audio_path = Path(audio_path).absolute()
    out_path = Path(out_path).absolute()
    for p in (video_path, audio_path):
        if not p.exists():
            raise FileNotFoundError(f"输入不存在: {p}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if latentsync_remote_available():
        return _remote_inference(
            video_path,
            audio_path,
            out_path,
            version,
            inference_steps,
            guidance_scale,
            timeout,
        )

    repo = os.environ.get("LATENTSYNC_DIR", _DEFAULT_DIR)
    if not os.path.isdir(repo):
        raise RuntimeError(
            f"未找到 LatentSync 仓库: {repo}。"
            "请 git clone https://github.com/bytedance/LatentSync 并 setup_env.sh，"
            "或设置 LATENTSYNC_REMOTE=1 使用 SSH 远端推理。"
        )

    ckpt = os.path.join(repo, "checkpoints", "latentsync_unet.pt")
    if not os.path.exists(ckpt):
        raise RuntimeError(
            f"未找到权重 {ckpt}。请从 HuggingFace ByteDance/LatentSync-1.6 下载。"
        )

    py = _python(repo)
    cfg = _unet_config(version)
    # 先写到仓库内临时路径，再 move（避免跨盘 Path.replace 问题）
    tmp_out = Path(repo) / "video_out_tmp.mp4"
    if tmp_out.exists():
        tmp_out.unlink()

    cmd = [
        py, "-m", "scripts.inference",
        "--unet_config_path", cfg,
        "--inference_ckpt_path", "checkpoints/latentsync_unet.pt",
        "--inference_steps", str(inference_steps),
        "--guidance_scale", str(guidance_scale),
        "--enable_deepcache",
        "--video_path", str(video_path),
        "--audio_path", str(audio_path),
        "--video_out_path", str(tmp_out),
    ]
    proc = subprocess.run(
        cmd,
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"LatentSync 推理失败: {(proc.stderr or proc.stdout)[-2000:]}"
        )
    if not tmp_out.exists():
        raise RuntimeError(
            f"LatentSync 未产出视频。stderr: {(proc.stderr or '')[-1000:]}"
        )
    shutil.move(str(tmp_out), str(out_path))
    return out_path
