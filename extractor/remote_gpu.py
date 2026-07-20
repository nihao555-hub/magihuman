"""通过 SSH 在单台 RTX 4090 上串行执行所有推理模型。"""

from __future__ import annotations

import json
import os
import shlex
import tempfile
import time
import uuid
from pathlib import Path


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def remote_ai_enabled() -> bool:
    return _truthy(os.environ.get("REMOTE_AI")) and all(
        os.environ.get(name)
        for name in (
            "REMOTE_SSH_HOST",
            "REMOTE_SSH_USER",
            "REMOTE_SSH_PASSWORD",
        )
    )


def _connect():
    try:
        import paramiko
    except ImportError as exc:
        raise RuntimeError("远端模型执行需要 paramiko") from exc

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=os.environ["REMOTE_SSH_HOST"],
        port=int(os.environ.get("REMOTE_SSH_PORT", "22")),
        username=os.environ["REMOTE_SSH_USER"],
        password=os.environ["REMOTE_SSH_PASSWORD"],
        timeout=30,
        look_for_keys=False,
        allow_agent=False,
    )
    transport = client.get_transport()
    if transport is not None:
        transport.set_keepalive(15)
    return client


def _run_ssh(client, command: str, timeout: int) -> str:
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
        if time.monotonic() > deadline:
            channel.close()
            raise TimeoutError(f"4090 远端任务超时（{timeout}s）")
        time.sleep(0.2)
    code = channel.recv_exit_status()
    if code:
        detail = ("".join(stderr) or "".join(stdout))[-5000:]
        raise RuntimeError(f"4090 远端任务失败(exit={code}): {detail}")
    return "".join(stdout)


def _short_command(command: str, timeout: int = 60) -> str:
    client = _connect()
    try:
        return _run_ssh(client, command, timeout)
    finally:
        client.close()


def _send_chunk(remote_path: str, chunk: bytes) -> None:
    client = _connect()
    transport = client.get_transport()
    if transport is None:
        client.close()
        raise RuntimeError("SSH transport 未建立")
    channel = transport.open_session()
    channel.settimeout(60)
    channel.exec_command(f"cat > {shlex.quote(remote_path)}")
    try:
        channel.sendall(chunk)
        channel.shutdown_write()
        deadline = time.monotonic() + 60
        while not channel.exit_status_ready():
            if time.monotonic() > deadline:
                raise TimeoutError("SSH 分块上传超时")
            time.sleep(0.05)
        if channel.recv_exit_status():
            raise RuntimeError("SSH 分块上传失败")
    finally:
        channel.close()
        client.close()


def _upload_file(local_path: Path, remote_path: str) -> None:
    chunk_size = 64 * 1024
    parts: list[str] = []
    with local_path.open("rb") as source:
        index = 0
        while chunk := source.read(chunk_size):
            part_path = f"{remote_path}.part.{index:06d}"
            for attempt in range(3):
                try:
                    _send_chunk(part_path, chunk)
                    break
                except Exception:
                    size = -1
                    try:
                        size = int(
                            _short_command(
                                f"stat -c %s {shlex.quote(part_path)}"
                            ).strip()
                        )
                    except Exception:
                        pass
                    if size == len(chunk):
                        break
                    if attempt == 2:
                        raise
                    time.sleep(1)
            parts.append(part_path)
            index += 1
    if not parts:
        _short_command(f": > {shlex.quote(remote_path)}")
        return
    glob = shlex.quote(remote_path) + ".part.*"
    _short_command(
        f"cat {glob} > {shlex.quote(remote_path)} && rm -f {glob}",
        timeout=120,
    )


def _receive_chunk(command: str) -> bytes:
    client = _connect()
    transport = client.get_transport()
    if transport is None:
        client.close()
        raise RuntimeError("SSH transport 未建立")
    channel = transport.open_session()
    channel.settimeout(60)
    channel.exec_command(command)
    output: list[bytes] = []
    stderr: list[bytes] = []
    try:
        while True:
            while channel.recv_ready():
                output.append(channel.recv(65536))
            while channel.recv_stderr_ready():
                stderr.append(channel.recv_stderr(65536))
            if channel.exit_status_ready() and not channel.recv_ready():
                break
            time.sleep(0.05)
        code = channel.recv_exit_status()
        if code:
            raise RuntimeError(
                f"SSH 分块下载失败(exit={code}): "
                + b"".join(stderr).decode("utf-8", "replace")[-1000:]
            )
        return b"".join(output)
    finally:
        channel.close()
        client.close()


def _download_file(remote_path: str, local_path: Path) -> None:
    chunk_size = 64 * 1024
    size = int(
        _short_command(f"stat -c %s {shlex.quote(remote_path)}").strip()
    )
    part = local_path.with_suffix(local_path.suffix + ".part")
    if part.exists():
        part.unlink()
    with part.open("wb") as output:
        for index in range((size + chunk_size - 1) // chunk_size):
            output.write(
                _receive_chunk(
                    " ".join(
                        [
                            "dd",
                            f"if={shlex.quote(remote_path)}",
                            f"bs={chunk_size}",
                            f"skip={index}",
                            "count=1",
                            "status=none",
                        ]
                    )
                )
            )
    if part.stat().st_size != size:
        part.unlink(missing_ok=True)
        raise RuntimeError("SSH 分块下载后的文件大小不一致")
    part.replace(local_path)


def _execute(
    task: str,
    uploads: dict[str, Path],
    arguments: dict[str, str],
    downloads: dict[str, Path],
    *,
    python: str | None = None,
    timeout: int = 7200,
) -> None:
    base = os.environ.get("REMOTE_AI_DIR", "/root/humen-ai").rstrip("/")
    worker_local = Path(__file__).resolve().parents[1] / "scripts" / "remote_gpu_worker.py"
    worker_remote = f"{base}/worker.py"
    job = f"{base}/jobs/humen_{uuid.uuid4().hex}"
    python = python or f"{base}/.venv/bin/python"
    try:
        _short_command(
            f"mkdir -p {shlex.quote(base)} {shlex.quote(job)}",
            timeout=30,
        )
        _upload_file(worker_local, worker_remote)
        for remote_name, local_path in uploads.items():
            _upload_file(local_path, f"{job}/{remote_name}")

        command = [
            f"cd {shlex.quote(base)}",
            "&&",
            shlex.quote(python),
            shlex.quote(worker_remote),
            shlex.quote(task),
        ]
        for flag, remote_name in arguments.items():
            command.extend([shlex.quote(flag), shlex.quote(f"{job}/{remote_name}")])
        run_command = " ".join(command)
        wrapped = (
            f"{run_command} > {shlex.quote(job + '/run.log')} 2>&1; "
            f"echo $? > {shlex.quote(job + '/exit_code')}"
        )
        _short_command(
            f"nohup bash -lc {shlex.quote(wrapped)} >/dev/null 2>&1 & "
            f"echo $! > {shlex.quote(job + '/pid')}",
            timeout=30,
        )

        deadline = time.monotonic() + timeout
        exit_code: int | None = None
        while time.monotonic() < deadline:
            try:
                status = _short_command(
                    f"if [ -f {shlex.quote(job + '/exit_code')} ]; "
                    f"then cat {shlex.quote(job + '/exit_code')}; "
                    "else echo RUNNING; fi",
                    timeout=30,
                ).strip()
                if status != "RUNNING":
                    exit_code = int(status)
                    break
            except Exception:
                pass
            time.sleep(10)
        if exit_code is None:
            try:
                _short_command(
                    f"kill $(cat {shlex.quote(job + '/pid')}) 2>/dev/null || true"
                )
            except Exception:
                pass
            raise TimeoutError(f"4090 远端任务超时（{timeout}s）")
        if exit_code:
            with tempfile.TemporaryDirectory(prefix="humen_remote_log_") as tmp:
                log_path = Path(tmp) / "run.log"
                _download_file(f"{job}/run.log", log_path)
                detail = log_path.read_text(
                    encoding="utf-8", errors="replace"
                )[-5000:]
            raise RuntimeError(
                f"4090 远端任务失败(exit={exit_code}): {detail}"
            )

        for remote_name, local_path in downloads.items():
            local_path.parent.mkdir(parents=True, exist_ok=True)
            _download_file(f"{job}/{remote_name}", local_path)
    finally:
        try:
            _short_command(f"rm -rf -- {shlex.quote(job)}", timeout=30)
        except Exception:
            pass


def transcribe_remote(audio_path: str | Path) -> dict:
    audio_path = Path(audio_path).absolute()
    with tempfile.TemporaryDirectory(prefix="humen_asr_") as tmp:
        result_path = Path(tmp) / "result.json"
        _execute(
            "asr",
            {"audio.wav": audio_path},
            {"--audio": "audio.wav", "--output": "result.json"},
            {"result.json": result_path},
        )
        return json.loads(result_path.read_text(encoding="utf-8"))


def rewrite_remote(text: str, instruction: str) -> tuple[str, str]:
    with tempfile.TemporaryDirectory(prefix="humen_rewrite_") as tmp:
        input_path = Path(tmp) / "input.json"
        output_path = Path(tmp) / "output.json"
        input_path.write_text(
            json.dumps(
                {"text": text, "instruction": instruction},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        _execute(
            "rewrite",
            {"input.json": input_path},
            {"--input": "input.json", "--output": "output.json"},
            {"output.json": output_path},
        )
        result = json.loads(output_path.read_text(encoding="utf-8"))
        return result["text"], f"remote-4090:{result['model']}"


def align_remote(text: str, audio_path: str | Path) -> list[tuple[float, float]]:
    audio_path = Path(audio_path).absolute()
    with tempfile.TemporaryDirectory(prefix="humen_align_") as tmp:
        text_path = Path(tmp) / "text.txt"
        output_path = Path(tmp) / "output.json"
        text_path.write_text(text, encoding="utf-8")
        _execute(
            "align",
            {"audio.wav": audio_path, "text.txt": text_path},
            {
                "--audio": "audio.wav",
                "--text": "text.txt",
                "--output": "output.json",
            },
            {"output.json": output_path},
        )
        result = json.loads(output_path.read_text(encoding="utf-8"))
        return [
            (start / 1000.0, end / 1000.0)
            for start, end in result["timestamp"]
        ]


def tts_remote(
    text: str,
    prompt_audio: str | Path,
    out_path: str | Path,
) -> Path:
    prompt_audio = Path(prompt_audio).absolute()
    out_path = Path(out_path).absolute()
    with tempfile.TemporaryDirectory(prefix="humen_tts_") as tmp:
        text_path = Path(tmp) / "text.txt"
        text_path.write_text(text, encoding="utf-8")
        _execute(
            "tts",
            {"text.txt": text_path, "prompt.wav": prompt_audio},
            {
                "--text": "text.txt",
                "--prompt-audio": "prompt.wav",
                "--output": "output.wav",
            },
            {"output.wav": out_path},
            python=os.environ.get(
                "INDEXTTS_REMOTE_PYTHON",
                "/root/index-tts/.venv/bin/python",
            ),
        )
    if not out_path.exists() or out_path.stat().st_size < 10_000:
        raise RuntimeError("4090 IndexTTS2 输出缺失或文件异常过小")
    return out_path
