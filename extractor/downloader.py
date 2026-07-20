"""基于 yt-dlp 的社媒链接解析与音频下载。

支持抖音 / 快手 / B站 / TikTok / YouTube 等 yt-dlp 覆盖的站点。
部分平台（抖音、B站海外 IP）需要 Cookie 才能稳定下载，
可传入 Netscape 格式 cookies.txt 或指定从浏览器读取。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests
import yt_dlp

URL_RE = re.compile(r"https?://[^\s\u4e00-\u9fff，。；！？、]+")


@dataclass
class DownloadResult:
    audio_path: Path
    title: str
    duration: float | None
    uploader: str | None
    webpage_url: str
    platform: str | None


def extract_url(text: str) -> str:
    """从用户粘贴的分享文本中提取第一个 URL（抖音分享口令常混杂中文）。"""
    match = URL_RE.search(text)
    if not match:
        raise ValueError(f"未在输入中找到链接: {text!r}")
    return match.group(0)


def _probe_duration(path: Path) -> float | None:
    ffmpeg = Path(os.environ.get("FFMPEG_BIN", "ffmpeg"))
    ffprobe = (
        ffmpeg.with_name("ffprobe.exe")
        if ffmpeg.name.lower() == "ffmpeg.exe"
        else "ffprobe"
    )
    try:
        proc = subprocess.run(
            [
                str(ffprobe), "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json", str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        data = json.loads(proc.stdout)
        return float(data["format"]["duration"])
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError):
        return None


def _download_douyin_audio(url: str, out_dir: Path) -> DownloadResult:
    """用隔离的无登录浏览器获取抖音 MSE 音轨，绕过失效的静态 Cookie。"""
    from playwright.sync_api import sync_playwright

    video_id_match = re.search(r"/video/(\d+)", url)
    if not video_id_match:
        raise ValueError(f"无法从抖音链接提取视频 ID: {url}")
    video_id = video_id_match.group(1)
    audio_path = out_dir / f"{video_id}.m4a"
    if audio_path.exists() and audio_path.stat().st_size >= 10_000:
        return DownloadResult(
            audio_path=audio_path,
            title="",
            duration=_probe_duration(audio_path),
            uploader=None,
            webpage_url=url,
            platform="Douyin",
        )
    edge = Path(
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    )
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    browser_executable = edge if edge.exists() else chrome
    if not browser_executable.exists():
        raise RuntimeError("未找到 Edge/Chrome，无法创建隔离的抖音下载会话")

    user_agent = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/138.0.0.0 Safari/537.36"
    )
    audio_urls: list[str] = []
    title = ""
    duration: float | None = None
    cookies: dict[str, str] = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=str(browser_executable),
            headless=True,
            args=["--disable-blink-features=AutomationControlled"],
        )
        context = browser.new_context(
            user_agent=user_agent,
            locale="zh-CN",
            viewport={"width": 1280, "height": 720},
        )
        page = context.new_page()

        def capture_media(response) -> None:
            media_url = response.url
            content_type = response.headers.get("content-type", "")
            if (
                "douyinvod.com" in media_url
                and "video/mp4" in content_type
                and ("media-audio" in media_url or "mime_type=audio" in media_url)
            ):
                audio_urls.append(media_url)

        page.on("response", capture_media)
        for attempt in range(3):
            page.goto(url, wait_until="domcontentloaded", timeout=90_000)
            for _ in range(30):
                if audio_urls:
                    break
                page.wait_for_timeout(500)
            if audio_urls:
                break
            if attempt < 2:
                page.goto("about:blank")
                page.wait_for_timeout(1000)
        title = re.sub(r"\s*-\s*抖音\s*$", "", page.title()).strip()
        if page.locator("video").count():
            value = page.locator("video").first.evaluate(
                "el => Number.isFinite(el.duration) ? el.duration : null"
            )
            if value:
                duration = float(value)
        cookies = {
            item["name"]: item["value"]
            for item in context.cookies("https://www.douyin.com")
        }
        browser.close()

    if not audio_urls:
        raise RuntimeError("抖音页面已打开，但未捕获到可下载音轨")

    headers = {"User-Agent": user_agent, "Referer": url}
    response = requests.get(
        audio_urls[-1],
        headers=headers,
        cookies=cookies,
        stream=True,
        timeout=120,
    )
    response.raise_for_status()
    with audio_path.open("wb") as output:
        for chunk in response.iter_content(1024 * 1024):
            if chunk:
                output.write(chunk)
    if audio_path.stat().st_size < 10_000:
        raise RuntimeError("捕获到的抖音音轨文件异常过小")

    return DownloadResult(
        audio_path=audio_path,
        title=title,
        duration=_probe_duration(audio_path) or duration,
        uploader=None,
        webpage_url=url,
        platform="Douyin",
    )


def download_audio(
    url_or_text: str,
    out_dir: str | Path = "downloads",
    cookies_file: str | Path | None = None,
    cookies_from_browser: str | None = None,
) -> DownloadResult:
    """解析链接并下载音频（m4a/mp3），返回本地路径与元信息。"""
    url = extract_url(url_or_text)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hostname = (urlparse(url).hostname or "").lower()
    if hostname == "douyin.com" or hostname.endswith(".douyin.com"):
        # yt-dlp 的插件加载器会把顶层 `extractor` 包替换成
        # `ytdlp_plugins.extractor`，与本项目包名冲突；抖音直接隔离处理。
        return _download_douyin_audio(url, out_dir)

    ydl_opts: dict = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "m4a",
            }
        ],
    }
    if cookies_file:
        ydl_opts["cookiefile"] = str(cookies_file)
    if cookies_from_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)

    app_extractor_package = sys.modules.get("extractor")
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    finally:
        if app_extractor_package is not None:
            sys.modules["extractor"] = app_extractor_package

    audio_path = out_dir / f"{info['id']}.m4a"
    if not audio_path.exists():
        candidates = sorted(out_dir.glob(f"{info['id']}.*"))
        if not candidates:
            raise FileNotFoundError(f"下载完成但未找到音频文件: {info['id']}")
        audio_path = candidates[0]

    return DownloadResult(
        audio_path=audio_path,
        title=info.get("title") or "",
        duration=info.get("duration"),
        uploader=info.get("uploader"),
        webpage_url=info.get("webpage_url") or url,
        platform=info.get("extractor_key"),
    )
