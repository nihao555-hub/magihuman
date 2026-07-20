# Human IP Studio · extractor（PRD V1.1 全链路）

服务端接口一览（`uvicorn extractor.server:app --port 8300`）：

| 接口 | PRD | 说明 |
|------|-----|------|
| `GET /hardware` | HW-001~006 | 显存识别 + 各步骤本地/云端适配计划 |
| `POST /precheck` | PRE-001~005 | 上传素材前置校验（嘈杂/晃动/远景/削波） |
| `POST /extract` | EXT 系列 | 链接/视频 → 文案 + 时间戳 |
| `POST /rewrite` | TXT 系列 | 文案改写 |
| `POST /tts` | AUD 系列 | 声音克隆（Fish S2.1-Pro 主选） |
| `POST /similarity` | 7.2 音色保真 | 声纹相似度质检 |
| `POST /align` | LIP-002 | 音频优先时长对齐 |
| `POST /lipsync` | LIP 系列 | 对口型（LipForcing/Sync-3/MuseTalk） |
| `POST /subtitles` | SUB 系列 | 强制对齐 + SRT/ASS + 关键词高亮/卡拉OK + 烧录 |
| `POST /materials/plan` | MAT 系列 | 关键词-素材映射（高级版） |
| `POST /cover` | COV 系列 | 关键帧候选 + 程序化中文排版封面 |
| `POST /export` | EXP 系列 | 9:16/3:4 双画幅 + 时长分层 + 最终质检 |
| `POST /pipeline/run` | ACC-001/003 | 七步流水线断点续跑与失败恢复 |

---

# 文案提取模块（链接 → 口播文案）

粘贴社媒视频链接，自动下载音频并本地转写出口播文案。

- 下载/链接解析：[yt-dlp](https://github.com/yt-dlp/yt-dlp)（178k+ stars，活跃维护），支持抖音、B站、TikTok、YouTube 等上千站点
- 中文 ASR：[FunASR](https://github.com/modelscope/FunASR) Paraformer-large（阿里官方，19k+ stars），本地推理，带 VAD、标点、句级时间戳

## 安装

```bash
pip install -r extractor/requirements.txt
```

需要系统已安装 FFmpeg。

## 使用

```bash
python -m extractor.cli "https://www.douyin.com/video/xxxxx" \
    --json transcript.json --srt transcript.srt
```

- 抖音等平台可能需要 Cookie：`--cookies cookies.txt` 或 `--cookies-from-browser chrome`
- GPU 加速：`--device cuda:0`
- 首次运行自动从 ModelScope 下载 Paraformer-large 模型（约 1GB），之后走本地缓存
- 输出：stdout 全文文案；`--json` 含元信息与句级时间戳分段；`--srt` 可直接作为字幕草稿

## 常驻服务（推荐，快约 3 倍）

CLI 每次运行需重新加载模型（约 40s）。常驻服务启动时加载一次，之后每条链接仅需下载+转写（约 15-20s）：

```bash
uvicorn extractor.server:app --host 127.0.0.1 --port 8300
```

```bash
curl -X POST http://127.0.0.1:8300/extract \
    -H "Content-Type: application/json" \
    -d '{"url": "https://www.douyin.com/video/xxxxx", "cookies_file": "cookies.txt"}'
```

返回 JSON 含 `text`（全文）、`segments`（句级时间戳）、`srt`（字幕文本）。健康检查：`GET /healthz`。

## 文案改写（DeepSeek API）

设置环境变量 `DEEPSEEK_API_KEY` 后，可按自定义要求改写提取出的文案（LLM 为流程中唯一使用 API 的环节）：

```bash
# CLI：提取 + 改写一步到位
python -m extractor.cli "<链接>" --rewrite "改写成更口语化的风格，突出悬念"

# 服务：单独改写已有文案
curl -X POST http://127.0.0.1:8300/rewrite \
    -H "Content-Type: application/json" \
    -d '{"text": "原始文案...", "instruction": "改写要求..."}'
# 或在 /extract 请求中带上 "rewrite": "改写要求"，一次返回原文+改写稿
```

可通过 `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL` 切换到其他 OpenAI 兼容供应商（如通义千问）。

## 声音克隆 TTS（2026.7 选型）

- 质量主选 `fish-s2.1`：**Fish Audio S2.1-Pro**。支持 83 种语言、短参考音频零样本克隆，以及 `[自然语言描述]` 情感/停顿控制。需 `FISH_API_KEY`。
- 本地旧路径 `indextts` / `cosyvoice`：仅显式选择时使用，不再标为 2026.7 SOTA。
- 付费降级 `minimax` / `moark`：保留兼容。
- 本地 S2-Pro 需要约 24GB 显存；当前 RTX 3060 6GB 不适合部署，因此质量模式走官方云 API。

默认 `engine=fish-s2.1`，不会在未提示的情况下回退到机械感更明显的旧模型。

```bash
# .env
# FISH_API_KEY=...
# FISH_TTS_MODEL=s2.1-pro

# 服务接口
curl -X POST http://127.0.0.1:8300/tts -H "Content-Type: application/json" \
  -d '{"text":"要朗读的新文案","prompt_audio":"/path/ref.wav","prompt_text":"参考音频准确原文","out_path":"outputs/tts.wav","engine":"fish-s2.1"}'
```

环境变量：`FISH_API_KEY`、`FISH_TTS_MODEL`、`FISH_S2_STYLE`、`TTS_ENGINE`。

## 声纹相似度质检（克隆音色 vs 原音色）

声音克隆后，用说话人验证模型客观衡量“克隆音频”与“原视频参考音频”的音色相似度（余弦相似度，越接近 1 越像同一人）：

```bash
# CLI
python -m extractor.similarity 原视频参考.wav 克隆输出.wav
# {"score": 0.8073, "same_speaker": true, "threshold": 0.5}

# 服务接口（首次调用时加载模型）
curl -X POST http://127.0.0.1:8300/similarity -H "Content-Type: application/json" \
    -d '{"reference": "/path/ref.wav", "cloned": "/path/tts_out.wav"}'
```

采用 3D-Speaker CAM++ 中文说话人验证模型（`campplus.onnx`，与 CosyVoice2 提取音色嵌入用的是同一模型），onnxruntime 本地推理、kaldi fbank 特征，无 sox 依赖，CPU 友好。默认从 `COSYVOICE_MODEL` 目录读取 `campplus.onnx`（即 CosyVoice2-0.5B 内已自带），也可用 `CAMPPLUS_ONNX` 环境变量或 `--model` 指定。需安装 `requirements-tts.txt`（含 onnxruntime / librosa）。

`score` 为两段音频说话人嵌入的余弦相似度，`same_speaker` 按 `threshold`（默认 0.5，可调）判定。适合作为克隆环节的自动质检门槛，也可用来横向对比不同 TTS 引擎（CosyVoice2 / IndexTTS2）的克隆保真度。实测参考：同一说话人的 CosyVoice2 克隆 vs 原音色 ≈ 0.81，不同说话人之间 ≈ 0.09-0.13。

## 原视频对口型（2026.7 选型）

- 开源 SOTA `lipforcing`：**LipForcing 14B**（2026-07-07 权重与推理代码）。输入原视频和目标语音，自动检测/对齐 512×512 人脸，默认只融合生成嘴部，人物其余区域沿用原视频。
- 商业精品 `sync3`：**Sync Labs sync-3**。适合追求 4K、遮挡、侧脸和复杂镜头的最终交付。
- 24GB 开源实用档 `latentsync`：**ByteDance LatentSync 1.6**（512×512，约 18GB 显存）。官方代码截至 2026-07 仍为 2025-06-20 的 `a229c39`，官方 1.6 权重发布于 2025-06-11；不存在可升级的“2026-07 LatentSync”。当前 RTX 4090 服务器上的权重已校验为官方 1.6。
- 本机草稿 `musetalk`：仅用于 6GB 机器快速预览，不标为 SOTA。

```bash
# .env
# LIPFORCING_API_URL=http://<48GB-GPU>:8400
# LIPFORCING_API_KEY=...
# SYNC_API_KEY=...          # 商业精品模式
# LATENTSYNC_REMOTE=1       # 24GB GPU 可通过 SSH 跑官方 1.6
# LATENTSYNC_REMOTE_DIR=/root/LatentSync
# LIPSYNC_ENGINE=auto       # LipForcing → Sync-3 → LatentSync → MuseTalk

# CLI / API
python -m extractor.lipsync 原视频.mp4 配音.wav 输出.mp4 --engine lipforcing
python -m extractor.lipsync 原视频.mp4 配音.wav 输出.mp4 --engine sync3
python -m extractor.lipsync 原视频.mp4 配音.wav 输出.mp4 --engine latentsync
curl -X POST http://127.0.0.1:8300/lipsync -H "Content-Type: application/json" \
  -d '{"video_path":"/path/src.mp4","audio_path":"/path/tts_out.wav","out_path":"outputs/lipsync.mp4","engine":"auto"}'
```

已克隆官方代码到 `D:/LipForcing`。14B 推理峰值约 37GB（预计算文本嵌入）或约 50GB（运行时 UMT5），因此当前 RTX 3060 6GB 必须使用 48GB 远程 GPU Worker。Worker 入口为 `scripts/lipforcing_worker.py`。

在 48GB Ubuntu GPU 主机上，将本仓库放到 `/opt/humen` 后执行：

```bash
bash /opt/humen/scripts/setup_lipforcing_worker.sh
# 按脚本末尾打印的 uvicorn 命令启动，再把地址写入本机 LIPFORCING_API_URL
```

部署脚本固定到已验证的官方提交 `fc86477`，预先生成 UMT5 文本嵌入并改用 `onnxruntime-gpu`。Worker 单并发执行，每个任务使用独立目录，并通过 ffprobe 校验最终 H.264/AAC 文件；官方脚本即使单样本失败也可能返回退出码 0，因此不会仅凭退出码判成功。

第四步会先把视频转为模型训练帧率 25fps；生成后恢复原视频帧率，并重新合入完整目标音频，确保最终时长和音轨以目标语音为准。Sync-3 直接上传单文件限制 20MB，`/lipsync` 默认先裁剪/对齐视频。

## 字幕、关键词素材与 AI 封面

- 字幕（SUB）：已知最终文案时用 **FunASR `fa-zh`** 做文本-音频强制对齐，不用 ASR 重新猜文案；SRT/ASS、关键词高亮、逐字卡拉 OK 和 libass 烧录均为确定性本地处理。
- 关键词配素材（MAT）：有 `DEEPSEEK_API_KEY` 时由配置的 DeepSeek 模型抽取关键词，否则使用本地规则；先匹配用户/内置素材库，未命中时可由 **`gpt-image-2`** 按完整文案语义生成。文案只有“小技巧”等泛词时不猜主题、不插入无关素材。
- 封面（COV）：默认直接保留原视频真实首帧，只做抖音式调色、黑描边白/黄大字和双画幅裁切，人物不交给图片模型重绘；仅显式传 `--ai-cover` 才启用生成式底图。

一分钟以上视频需要约 300–450 字的完整口播文案（实际长度由语速决定），并使用高级版导出。原视频应不短于目标音频；本例源视频 100 秒，可直接支持约 60–90 秒成片：

```bash
python scripts/run_full_pipeline.py \
  --text-file scripts/my_60s_script.txt \
  --cover-title "具体主题标题" \
  --material-keywords "具体对象,具体场景"
```

流水线先生成长配音，再按音频时长裁剪/轻微慢放画面，随后执行对口型、FunASR 字幕、主题素材和双画幅导出。默认不叠加可见的 “AI Generated” 水印。

## 音视频时长对齐（音频优先，PRD 4.4 LIP-002）

成片音轨 100% 使用目标语音（LIP-011）；画面向音频时长看齐，帧率不变（LIP-012）：

| 情况 | 策略 |
|------|------|
| 音频 ≤ 视频 | `trim`：裁掉视频尾部 |
| 音频略长（≤8%） | `slowdown`：视频整体轻微慢放补齐 |
| 音频远长于视频 | `pingpong`：正放+倒放来回拼接再裁齐 |

```bash
# CLI（FFMPEG_BIN 指定 ffmpeg 路径）
python -m extractor.av_align 原视频.mp4 目标语音.wav outputs/aligned.mp4
# {"strategy": "trim", "video_duration": 100.31, "audio_duration": 4.807, ...}

# 服务接口；/lipsync 默认 align_first=true 自动先对齐
curl -X POST http://127.0.0.1:8300/align -H "Content-Type: application/json" \
  -d '{"video_path":"/path/src.mp4","audio_path":"/path/tts.wav","out_path":"outputs/aligned.mp4"}'
```

## 内存要求

Paraformer-large CPU 推理峰值内存约 6-8GB；内存不足时建议开启 swap 或使用 GPU。
