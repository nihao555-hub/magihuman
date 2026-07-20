"""bitahub GPU 服务器远程执行工具（paramiko，密码登录）。

用法：
    python scripts/remote.py "nvidia-smi"
    python scripts/remote.py --put 本地文件 远端路径
    python scripts/remote.py --get 远端文件 本地路径
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import paramiko


def _load_env() -> None:
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def connect() -> paramiko.SSHClient:
    _load_env()
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=os.environ["REMOTE_SSH_HOST"],
        port=int(os.environ.get("REMOTE_SSH_PORT", "22")),
        username=os.environ.get("REMOTE_SSH_USER", "root"),
        password=os.environ["REMOTE_SSH_PASSWORD"],
        timeout=30,
        look_for_keys=False,
        allow_agent=False,
    )
    return client


def run(command: str, timeout: int = 3600) -> int:
    client = connect()
    try:
        transport = client.get_transport()
        channel = transport.open_session()
        channel.settimeout(timeout)
        channel.exec_command(command)
        while True:
            if channel.recv_ready():
                sys.stdout.write(
                    channel.recv(65536).decode("utf-8", "replace")
                )
                sys.stdout.flush()
            if channel.recv_stderr_ready():
                sys.stdout.write(
                    channel.recv_stderr(65536).decode("utf-8", "replace")
                )
                sys.stdout.flush()
            if channel.exit_status_ready() and not channel.recv_ready() \
                    and not channel.recv_stderr_ready():
                break
        code = channel.recv_exit_status()
        print(f"\n[REMOTE_EXIT={code}]")
        return code
    finally:
        client.close()


def put(local: str, remote: str) -> None:
    client = connect()
    try:
        sftp = client.open_sftp()
        sftp.put(local, remote)
        print(f"uploaded {local} -> {remote}")
    finally:
        client.close()


def get(remote: str, local: str) -> None:
    client = connect()
    try:
        sftp = client.open_sftp()
        sftp.get(remote, local)
        print(f"downloaded {remote} -> {local}")
    finally:
        client.close()


if __name__ == "__main__":
    if sys.argv[1] == "--put":
        put(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--get":
        get(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(run(sys.argv[1]))
