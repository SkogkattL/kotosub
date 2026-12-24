# kotosub

[![Python 3.11-3.14](https://img.shields.io/badge/python-3.11--3.14-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Formats: ASS | SRT | LRC | VTT](https://img.shields.io/badge/formats-ASS%20%7C%20SRT%20%7C%20LRC%20%7C%20VTT-orange)](#核心功能)
[![Local-First](https://img.shields.io/badge/privacy-local--first-purple)](#快速上手--nsfw-模式--nsfw-配合-video-或-asmr)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/skogkatt)

[English](README.md) | **简体中文** | [繁體中文](README.zh-Hant.md) | [日本語](README.ja.md)

**面向视频、电影、音频与 ASMR 的本地日语字幕生成工具。**

`kotosub` 可将日语媒体（`.mkv`、`.mp4`、`.wav`、`.flac`、`.mp3` 或已有 `.srt`/`.ass` 字幕）完全在本地转换为经过校验的 `.ass`、`.srt`、`.lrc` 与 `.vtt` 字幕。

### 核心功能

- **支持视频、电影与多音轨 ASMR 文件夹：** 支持单个视频/电影或整个音频专辑目录。视频模式输出 `.ass` 与 `.srt`（自动匹配视频分辨率）；ASMR 模式输出 `.lrc` 与 `.vtt`，内置耳语友好音频滤波及立体声/双耳（人头麦）声道处理（`mono_mix`、`left`、`right`、`dual_merge`）。
- **纯本地隐私 NSFW 模式（`--nsfw`）：** 可与 `--mode video` 及 `--mode asmr` 自由组合。强制锁定本地模型（绝不外发云端 API），运行前自动检测模型是否拒答，提供呼吸/喘息重复循环清理（`--vocalization-policy`），并在保存语音转写缓存后自动删除临时 WAV 文件。
- **多语言与双语字幕：** 支持简体中文（`zh-Hans` / `cn`）、繁体中文（`zh-Hant` / `tw`）、香港繁体（`zh-HK` / `hk`）、英语（`en`）以及纯日语原文（`ja` / `jp`），支持单语、双语同屏或独立日语轨（`--source-track [off|bilingual|separate]`）。
- **自定义术语表与人名规则（`-b`）：** 支持叠加多个 YAML/TOML 术语表文件，自动修正语音识别常见错字，并在整部剧集或专辑中统一角色译名。
- **快速重译与断点续传：** 语音转写结果自动缓存在 `.kotosub_cache/` 中。修改译名、切换目标语言或更改输出格式时，用 `kotosub retranslate` 即可直接重译，无需重新识别音频；中途中断的翻译也会从断点自动恢复。
- **运行前体检与自动质检报告：** 长任务开始前自动做快速健康检查；翻译完成后逐句检查漏译、残留假名、简繁混杂、阅读速度过快、术语遗漏与模型拒答，并在字幕旁生成 `*.report.json` 方便快速复核。
- **轻量纯 Python 核心：** 核心安装仅依赖纯 Python（`3.11–3.14`）。本地语音识别（`faster-whisper` / CUDA）与人声分离（`demucs` / `audio-separator`）均为可选组件；翻译端可对接任意 OpenAI 兼容本地服务（`llama-server`、Ollama、LM Studio 或 vLLM）。

---

## 模型怎么选？

| 使用场景 | 推荐语音识别模型（ASR） | 推荐本地翻译大模型（LLM） | 建议参数 / 说明 |
| :--- | :--- | :--- | :--- |
| **视频、动画、电影与大文件（30–120+ 分钟）** | `large-v3-turbo`（`faster-whisper`） | `Qwen3-8B`（8 GB 显存）或 `Qwen3-14B`（12–16 GB 显存） | `--mode video --separator none`（NVIDIA 显卡装 `[whisper-cuda]` 可提速约 15–20 倍；仅在背景音乐极吵时启用 `2pass` 人声分离） |
| **普通 ASMR / 轻声耳语** | `anime-whisper`（或 `large-v3-turbo`） | `Qwen3-8B` 或 `Qwen3-14B` | `--mode asmr`（默认 `separator = "none"`，完整保留轻声耳语） |
| **NSFW ASMR / 亲密耳语音频** | `anime-whisper` | `Huihui-Qwen3-8B-abliterated-v2` *（全语言通用）* 或 `Huihui-HY-MT1.5-7B-abliterated` *（`zh-Hans` / `en`，需 `llama-server`）* | `--mode asmr --nsfw`（`anime-whisper` 能准确识别普通 Whisper 容易漏掉的轻声/亲密台词） |
| **NSFW 视频** | `anime-whisper` *（轻声/气音多）* 或 `large-v3-turbo` *（正常对白）* | `Huihui-Qwen3-8B-abliterated-v2`（8–10 GB）或 `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive`（10–12 GB） | `--mode video --nsfw`（锁定纯本地，默认关闭人声分离） |
| **纯 CPU / 低显存（4–6 GB）** | `large-v3-turbo` *（CPU `int8`）* | `Qwen3-4B` *（全语言）* 或 `HY-MT1.5-1.8B` *（`zh-Hans` / `en`，需 `llama-server`）* | `--preset lite-cpu`（`separator = "none"`） |
| **高质量（16–24 GB 显存 / 32 GB+ Mac）** | `large-v3-turbo` *（视频）* 或 `anime-whisper` *（ASMR）* | `Qwen3-14B`、`Qwen3-30B-A3B`、`Qwen3-32B` 或 `Gemma-4-26B-A4B` | `--preset quality-16gb` 或 `--preset max-24gb` |

> **为什么没有列出 `TranslateGemma` 和 `Sakura`？**
> `TranslateGemma` 的对话模板不支持 `system` 系统提示词和结构化 JSON 批量输入；`Sakura` 微调模型是针对固定纯文本提示词训练的，不适合严格的 JSON 批量字幕格式。为获得稳定结果，建议直接使用上表推荐的模型（或参阅下方[模型清单](#模型清单)中经过验证的模型）。

---

## 环境要求

- **操作系统：** Windows 10/11、macOS（Apple Silicon 或 Intel）或 Linux
- **Python：** `3.11–3.14`（`>=3.11,<3.15`，使用 `uv` 时自动管理）
- **包管理工具：** [`uv`](https://docs.astral.sh/uv/)
- **FFmpeg（`ffmpeg` + `ffprobe`）：** 处理视频/音频时必需（仅翻译 `.srt`/`.ass` 时可省略）
- **Windows Visual C++ 运行库（x64）：** 新装 Windows 使用本地 `faster-whisper`（`ctranslate2.dll`）时必需
- **本地大模型服务：** 任意 OpenAI 兼容服务——推荐 [`llama-server`](https://github.com/ggml-org/llama.cpp)，也支持 [Ollama](https://ollama.com/)、[LM Studio](https://lmstudio.ai/) 或 vLLM（使用 `-t ja` 时无需 LLM）
- **磁盘空间：** `kotosub` 本体仅几 MB，本地语音与翻译模型权重通常需要 **5–25 GB**。

---

## 安装指南

### 1. 安装基础依赖

1. **安装 `uv`：**

   ```powershell
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **安装 `ffmpeg`（含 `ffprobe`）：**

   ```powershell
   # Windows (PowerShell)
   winget install Gyan.FFmpeg
   ```

   ```bash
   # macOS
   brew install ffmpeg

   # Ubuntu / Debian
   sudo apt update && sudo apt install -y ffmpeg
   ```

3. **仅 Windows（使用 `faster-whisper` 时）：** 安装 **Microsoft Visual C++ Redistributable (x64)** 以避免 `ctranslate2.dll` 加载失败：

   ```powershell
   winget install Microsoft.VCRedist.2015+.x64
   ```

   *（或直接下载 [aka.ms/vs/17/release/vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe)。）*

4. **安装本地 LLM 服务：**
   - **推荐：** [`llama.cpp`](https://github.com/ggml-org/llama.cpp)（`llama-server`），原生支持严格 `json_schema` 语法约束、KV 缓存量化、Flash Attention 以及按请求关闭思考模式（`enable_thinking = false`）。
   - **其他选择：** [Ollama](https://ollama.com/)（`http://127.0.0.1:11434/v1`）、[LM Studio](https://lmstudio.ai/)（`http://127.0.0.1:1234/v1`）或 vLLM。

5. **可选——人声分离器（仅背景音乐很重的视频需要）：**

   ```bash
   # 兼容性最好（8 GB 显卡 / Mac）
   uv tool install demucs

   # 最高分离质量（12-24 GB 显卡 / Apple Silicon）
   uv tool install "audio-separator[gpu]"
   ```

   *（ASMR、轻声对话或使用 `--separator none` 时无需安装。）*

### 2. 安装 `kotosub`

按硬件选择对应版本。请务必带上 `--python "<3.15"`，避免 `uv` 在全新电脑上自动拉取尚未兼容 `onnxruntime` 的 Python 3.15：

```bash
# Windows / Linux NVIDIA 显卡（推荐：自带 CUDA 12 + cuDNN 9 运行库，免装完整 CUDA Toolkit）
uv tool install --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"

# macOS / 纯 CPU / 已配置系统 CUDA（缺少 CUDA DLL 时会自动回退到 CPU int8）
uv tool install --python "<3.15" "kotosub[whisper] @ git+https://github.com/SkogkattL/kotosub.git"

# 纯 Python 核心版（仅翻译已有 .srt/.ass 字幕或外接 HTTP 语音识别服务）
uv tool install --python "<3.15" "git+https://github.com/SkogkattL/kotosub.git"
```

验证安装：

```bash
kotosub --version
kotosub --help
```

---

## 快速上手 — 视频与普通 ASMR

### 1. 生成配置文件与术语表模板

```bash
# 视频 / 动画 / 电影（8-10 GB 显卡或 16 GB Mac）
kotosub init --preset balanced-8gb -t zh-Hans

# ASMR / 音频专辑目录（默认输出 .lrc + .vtt，关闭人声分离）
kotosub init --mode asmr --preset balanced-8gb -t zh-Hans
```

可选预设：`lite-cpu`、`balanced-8gb`、`quality-16gb`、`max-24gb`。所有预设默认使用内置 `faster-whisper`（`large-v3-turbo`）和已关闭思考模式的 Qwen3。

> **ASMR 提示：** 打开 `kotosub.toml`，将 `[asr]` 下的 `model` 改为 `"anime-whisper"`，轻声耳语识别效果明显更好（`kotosub` 会自动解析模型仓库地址）。

### 2. 启动本地大模型服务

启动 `llama-server`，确保 `--alias` 与 `kotosub.toml` 中的 `[llm.local].model` 一致。8–10 GB 显存建议加上 `-np 1 -ctk q8_0 -ctv q8_0 -fa on`，为 `faster-whisper` 留出充足显存：

```bash
llama-server \
  -m /path/to/Qwen3-8B-Q5_K_M.gguf \
  --alias Qwen3-8B \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 4096 \
  -np 1 -ngl 99 -fa on \
  -ctk q8_0 -ctv q8_0
```

> **Qwen3 / Qwen3.5 与 Gemma 4：** 务必保持 `[llm.local.extra_body]` 中的 `chat_template_kwargs = { enable_thinking = false }`（`kotosub init` 会自动写入），避免思考过程（`<think>` 标签）拖慢速度或混入译文输出。旧版 `llama-server` 需加 `--jinja`。

### 3. 检查环境

```bash
# 检查 ffmpeg、人声分离器、语音识别、LLM 服务与模型配置
kotosub doctor

# 运行快速预检（也可传入真实媒体文件以测试音频）
kotosub smoketest --mode fast -b binding.yaml
```

### 4. 生成字幕

```bash
# 单个视频或电影（未安装人声分离器时加上 --separator none）
kotosub run movie.mkv --separator none -b binding.yaml -t zh-Hans

# 双语字幕（中文 + 日语）并指定片头/片尾歌词时间段
kotosub run episode04.mkv \
  --separator none \
  -b series.yaml -b ep04.yaml \
  -t zh-Hant \
  --source-track bilingual \
  --lyrics-range 01:30-03:00 \
  --lyrics-range 22:10-23:40

# 整个 ASMR 音频目录 -> 每轨生成 .lrc、.vtt 与质检报告
kotosub run ./voice_album --mode asmr -b character.yaml -t zh-Hans

# 基于缓存直接重译（修改译名或切换语言，跳过语音识别）
kotosub retranslate movie.mkv -b fixed_names.yaml -t en -f srt

# 直接翻译已有日语字幕文件（跳过 FFmpeg 与语音识别）
kotosub run episode04.ja.srt -b series.yaml -t zh-HK -f ass

# 仅生成日语原文时间轴（无需启动 LLM 服务）
kotosub run episode04.mkv --separator none -t ja
```

---

## 快速上手 — NSFW 模式（`--nsfw` 配合 `video` 或 `asmr`）

添加 `--nsfw`（或在 `kotosub.toml` 中设置 `nsfw = true`）后：
- **强制纯本地运行：** 自动关闭任何云端接口回退，隐私内容绝不离开本机。
- **运行前拒答检测：** 预检阶段先用一条亲密日语测试句验证模型，若出现拒答或说教则立即中止。
- **呼吸/喘息重复循环过滤：** 默认压缩重复的呼吸与喘息识别循环（`--vocalization-policy [drop|compact|keep]`），后续可随时通过 `kotosub retranslate` 调整，无需重新转写音频。
- **临时音频清理：** 保存 `.asr.json` 后立即删除临时 WAV；`--mode video --nsfw` 默认关闭人声分离以保留低音量对白。

### 配置与运行步骤

1. **生成 NSFW 配置：**

   ```bash
   # 8-10 GB 显卡（自动选用 Huihui-Qwen3-8B-abliterated-v2，全语言适用）
   kotosub init --mode asmr --nsfw --preset balanced-8gb -t zh-Hans

   # 10-24 GB 显卡（自动选用 Qwen3.5-9B-Uncensored-HauhauCS-Aggressive；zh-HK 自动选用 Huihui-Qwen3-8B-abliterated-v2）
   kotosub init --mode asmr --nsfw --preset quality-16gb -t en
   ```

   处理 ASMR / 轻声 NSFW 音频时，请将 `kotosub.toml` 中 `[asr].model` 改为 `"anime-whisper"`。

2. **启动无审查 / 去除拒绝限制（abliterated）的本地模型：**

   ```bash
   llama-server \
     -m /path/to/Huihui-Qwen3-8B-abliterated-v2-Q6_K.gguf \
     --alias Huihui-Qwen3-8B-abliterated-v2 \
     --host 127.0.0.1 --port 8080 \
     --ctx-size 4096 \
     -np 1 -ngl 99 -fa on \
     -ctk q8_0 -ctv q8_0
   ```

   *（如果仅翻译 `zh-Hans` 或 `en`，也可以选用更轻快的 `Huihui-HY-MT1.5-7B-abliterated`：将 `-m`、`--alias` 指向该模型并更新 `kotosub.toml` 中的 `[llm.local].model`，`kotosub` 会在 `llama-server` 上自动启用严格 JSON 语法约束。）*

3. **预检并运行：**

   ```bash
   kotosub doctor --mode asmr --nsfw
   kotosub smoketest ./asmr_album --profile asmr --nsfw --mode full

   # 整个 NSFW ASMR 目录
   kotosub run ./asmr_album --mode asmr --nsfw -t zh-Hans

   # 单个 NSFW 视频
   kotosub run clip01.mp4 --mode video --nsfw -t zh-Hans

   # 切换喘息过滤策略重新生成（复用缓存，跳过语音识别）
   kotosub retranslate ./asmr_album/01.wav --mode asmr --nsfw --vocalization-policy drop
   ```

---

## 模型清单

可随时在命令行按显存、语言或领域筛选内置模型目录：

```bash
kotosub models --vram 8
kotosub models --domain nsfw
kotosub models --stage asr
kotosub models --stage llm -t zh-HK --json
```

### 硬件预设（`kotosub init --preset <name>`）

| 预设 | 目标配置 | 默认 ASR | 默认普通 LLM（`batch_size`） | 默认 `--nsfw` LLM |
| :--- | :--- | :--- | :--- | :--- |
| `lite-cpu` | 纯 CPU / 8 GB 内存 | `faster-whisper`（`large-v3-turbo`） | `Qwen3-4B`（`12`） | `Huihui-Qwen3-8B-abliterated-v2` |
| `balanced-8gb` | 8–10 GB 显卡 / 16 GB Mac | `faster-whisper`（`large-v3-turbo`） | `Qwen3-8B`（`16`） | `Huihui-Qwen3-8B-abliterated-v2` |
| `quality-16gb` | 12–16 GB 显卡 / 32 GB Mac | `faster-whisper`（`large-v3-turbo`） | `Qwen3-14B`（`25`） | `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` |
| `max-24gb` | 24 GB 显卡 / 36 GB+ Mac | `faster-whisper`（`large-v3-turbo`） | `Qwen3-30B-A3B`（`30`） | `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` |

### 普通翻译大模型

| 模型 ID | 约占显存 | 最适合 | 支持语言 | 批次（推荐 / 上限） | 说明 |
| :--- | ---: | :--- | :--- | :---: | :--- |
| `Qwen3-4B` | 3.0 GB | 纯 CPU / 4–6 GB 显卡 / 8 GB Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 12 / 20 | 轻量 Apache 2.0 模型，需设置 `enable_thinking = false`。 |
| `Qwen3-8B` | 4.6 GB | **8 GB 显卡 / 电影与大文件** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 16 / 30 | 8 GB 显卡主力推荐，简/繁/港/英均表现稳定；需关闭思考模式。 |
| `Qwen3-14B` | 8.3 GB | **12–16 GB 显卡 / 长电影** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 25 / 35 | 中高端主力，大批量与严格术语表表现极稳；需关闭思考模式。 |
| `Qwen3-30B-A3B` | 18.0 GB | 24 GB 显卡 / 36 GB+ Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 30 / 40 | 高速 MoE 架构，对白翻译自然；需关闭思考模式。 |
| `Qwen3-32B` | 19.0 GB | 24 GB 显卡 / 36 GB+ Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 30 / 40 | 稠密 32B 模型，本地翻译质量天花板；需关闭思考模式。 |
| `Gemma-4-26B-A4B` | 18.0 GB | 24 GB 显卡 / 32–36 GB Mac | `en`, `zh-Hant`, `zh-HK`, `zh-Hans` | 30 / 40 | 高速 MoE（约 3.8B 激活参数），英文与繁体中文表达自然；需关闭思考模式并在 `llama-server` 开启 `--jinja`。 |
| `HY-MT1.5-1.8B` | 2.0 GB | 超轻量 CPU / 4 GB 显卡 | `zh-Hans`, `en` | 12 / 20 | 专用翻译模型，需 `llama-server`/vLLM 的 `json_schema` 约束；繁中/港繁请选 Qwen3。 |
| `HY-MT1.5-7B` | 5.0 GB | 8 GB 显卡（仅 `zh-Hans` / `en`） | `zh-Hans`, `en` | 16 / 25 | 快速专用翻译模型，需 `json_schema` 约束；繁中/港繁请选 Qwen3。 |

### NSFW / 无审查翻译大模型

| 模型 ID | 约占显存 / 量化 | 最适合 | 支持语言 | 批次（推荐 / 上限） | 说明 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `Huihui-Qwen3-8B-abliterated-v2` | 7.0 GB *（Q5_K_M / Q6_K）* | **8–10 GB 显卡 NSFW 首选** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 16 / 30 | 严格 JSON 最稳定、全语言支持；需关闭思考模式。 |
| `Huihui-HY-MT1.5-7B-abliterated` | 6.0 GB *（Q5_K_M / Q6_K）* | **轻量 NSFW ASMR（`zh-Hans` / `en`）** | `zh-Hans`, `en` | 16 / 25 | 速度快、零拒答，需搭配 `llama-server`/vLLM 的 `json_schema` 语法约束；繁中/港繁请改用 `Huihui-Qwen3`。 |
| `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` | 7.5 GB *（Q4_K_M / Q5_K_M）* | **10–16 GB 显卡进阶 NSFW** | `zh-Hans`, `zh-Hant`, `en` | 16 / 30 | 上下文理解与日译英/中文表达强、零拒答；需关闭思考模式。 |

### 语音识别（ASR）模型

| 模型 ID | 后端 | 约占显存 | 最适合 | 说明 |
| :--- | :--- | ---: | :--- | :--- |
| `faster-whisper-large-v3-turbo` | `faster-whisper` | 3.0 GB | **视频、电影、动画与大文件** | 速度快且带词级时间戳（`large-v3-turbo`）。搭配 `[whisper-cuda]` 在 RTX 3080 上约 2 分钟即可转写完 80 分钟电影。 |
| `anime-whisper` | `faster-whisper` | 2.5 GB | **ASMR、NSFW 与轻声耳语** | 自动解析为 `quantumcookie/anime-whisper-ct2`。能听清 `large-v3-turbo` 容易漏掉的轻声/亲密台词，内置 Silero VAD 自动分句打轴。 |
| `kotoba-whisper-v2` | `faster-whisper` | 2.5 GB | 快速日语对白 | 自动解析为 `kotoba-tech/kotoba-whisper-v2.0-faster`，同样自动采用 Silero VAD 分句打轴。 |
| `Qwen3-ASR-0.6B` / `1.7B` *（进阶）* | `qwen3-asr-http` | 2.0–5.0 GB | Linux HTTP 语音服务 | 原生 `vllm serve` 不带词级时间戳，需自行封装 `Qwen3-ForcedAligner-0.6B` 与 `--served-model-name`。 |

---

## 常见问题（Q&A）

**Q：Windows 安装时因 Python 3.15 缺少 `onnxruntime` 预编译包（wheel）报错怎么办？**
在 `uv tool install` 中加上 `--python "<3.15"`（或 `--python 3.13`）。未预装 Python 的全新 Windows 系统上，`uv` 否则可能会先自动下载 Python 3.15，忽略 `kotosub` 的版本限制。

**Q：Windows 运行 `faster-whisper` 报错 `ctranslate2.dll` / `DLL load failed`？**
安装 Microsoft Visual C++ 运行库（x64）：
```powershell
winget install Microsoft.VCRedist.2015+.x64
```

**Q：我有 NVIDIA 显卡，为什么提示 `cublas64_12.dll not found; falling back to CPU (int8)`？**
普通 `kotosub[whisper]` 不包含 CUDA 运行库，因此 `kotosub` 会自动回退到 CPU 防止崩溃。改装 `[whisper-cuda]` 即可免装 CUDA Toolkit 直接跑 GPU 加速：
```bash
uv tool install --force --reinstall --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"
```

**Q：跑完提示 `exit code 2 (FLAGGED)`，是失败了吗？**
不是！所有字幕都已完整生成。退出码 `2` 只是提醒你至少有一句触发了质检标记（例如极轻耳语识别置信度偏低、某句阅读速度偏快或残留了一个假名）。打开字幕旁边的 `*.report.json` 即可按时间戳定位查看。

**Q：为什么 `large-v3-turbo` 在 ASMR / NSFW 里漏掉了轻声台词？**
标准 Whisper 模型往往会把非常轻的气音或亲密台词过滤掉。请在 `kotosub.toml` 中将 `[asr].model` 改为 `"anime-whisper"`，并配合 `--mode asmr` 与 `separator = "none"`。

**Q：用 `anime-whisper` 或 `kotoba-whisper-v2` 跑 `smoketest` 时提示 `WARN_ASR_NO_WORD_TIMESTAMPS`？**
这两个蒸馏模型不支持词级时间戳对齐，`kotosub` 会自动用 Silero VAD 生成精准的逐句时间轴。该警告无害，如需消除可在 `[asr]` 中设置 `word_timestamps = false`。

**Q：跑视频时报 `ERR_SEPARATOR_NOT_FOUND`？**
`balanced-8gb` 等视频预设默认开启 `separator = "2pass"`（需要 `demucs` 或 `audio-separator`）。直接加上 `--separator none` 即可运行（大多数动画与电影配合 `large-v3-turbo` 效果已经很好），或执行 `uv tool install demucs`。

**Q：`Qwen3` 或 `Gemma-4` 特别慢，或报 `ERR_LLM_THINK_LEAK`？**
确认 `kotosub.toml` 中已关闭思考模式：
```toml
[llm.local.extra_body]
chat_template_kwargs = { enable_thinking = false }
```
旧版 `llama-server` 启动时需加上 `--jinja`。

**Q：`kotosub doctor` 提示 `model '...' not listed in /v1/models` 或 `ERR_LLM_UNREACHABLE`？**
确认本地 LLM 服务正在 `[llm.local].base_url`（默认 `http://127.0.0.1:8080/v1`）上运行，且启动时的 `--alias`（或 Ollama 模型名）与 `kotosub.toml` 里的 `[llm.local].model` 完全一致。

**Q：8–10 GB 显卡同时跑 `llama-server` 和 `faster-whisper` 爆显存怎么办？**
启动 `llama-server` 时加上 `-np 1 -ctk q8_0 -ctv q8_0 -fa on`（将 KV 缓存限制为单个并发槽位，可省下 1 GB 以上显存），使用 Q5/Q6 量化 7B–8B 模型，或改装 `[whisper]` 让语音识别在 CPU（`int8`）上运行，把显存留给 LLM。

**Q：本地模型拒绝翻译 NSFW 内容（`ERR_LLM_REFUSAL`）？**
改用无审查 / 去除拒绝限制（abliterated）的本地模型（`Huihui-Qwen3-8B-abliterated-v2`、`Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` 或仅需 `zh-Hans`/`en` 时的 `Huihui-HY-MT1.5-7B-abliterated`）并加上 `--nsfw`。

**Q：改了人名术语表或想换一种目标语言，怎么避免重新转写音频？**
直接使用 `kotosub retranslate` 复用 `.kotosub_cache/` 里的识别缓存：
```bash
kotosub retranslate movie.mkv -b updated_names.yaml -t en --no-resume
```

**Q：可以通过 GUI 或批处理脚本调用 `kotosub` 吗？**
可以。面向人类阅读的日志与表格始终输出到 `stderr`；除非显式传入 `--json-events`（结构化 NDJSON 进度事件）或在 `kotosub models` 中使用 `--json`，否则 `stdout` 保持干净无输出。

---

## 退出码

| 退出码 | 含义 |
| ---: | :--- |
| `0` | 成功——已生成字幕与 `*.report.json`，0 处质检标记。 |
| `2` | 完成但有质检标记——字幕已正常生成，可查阅 `*.report.json`。 |
| `10` | 配置、命令行参数或术语表格式错误。 |
| `15` | 预检未通过（已在正式处理前中止并写入预检报告）。 |
| `20` | 媒体读取、FFmpeg、字幕解析或人声分离错误。 |
| `30` | 语音识别（ASR）失败，或 `retranslate` 找不到识别缓存。 |
| `40` | 本地/远程 LLM 服务无法连接、鉴权失败或请求出错。 |
| `1` | 未预期内部错误或用户中断。 |

---

## 更新与卸载

### 更新

```bash
uv tool install --force --reinstall --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"
```

### 彻底卸载

1. 卸载命令行工具：
   ```bash
   uv tool uninstall kotosub
   # 如安装过分离器：
   uv tool uninstall demucs
   uv tool uninstall audio-separator
   ```
2. 删除工作目录中生成的 `.kotosub_cache/`、`kotosub.toml`、`binding.yaml` 及 `*.report.json` / `*.smoketest.report.*`。
3. 删除全局配置目录（如有）：
   - **Windows：** `%LOCALAPPDATA%\kotosub`（及 `%APPDATA%\kotosub`）
   - **macOS：** `~/Library/Application Support/kotosub`
   - **Linux：** `~/.config/kotosub`
4. 可选——清理模型缓存目录 `~/.cache/huggingface`（Windows 为 `%USERPROFILE%\.cache\huggingface`）、本地 `.gguf` 文件或运行 `uv cache clean`。

---

## 开发与测试

```bash
git clone https://github.com/SkogkattL/kotosub.git
cd kotosub
uv sync --dev
uv run pytest -v
uv run mypy --strict src tests
uv run ruff check src tests
```

---

## 支持项目

如果 `kotosub` 帮到了你，欢迎在 [Ko-fi](https://ko-fi.com/skogkatt) 请我喝杯咖啡。

---

## 许可证

**MIT**（[LICENSE](LICENSE)）——个人与商业使用均免费。`kotosub` 不内置任何 AI 模型权重，使用前请自行确认所选本地 ASR/LLM 模型的许可协议。
