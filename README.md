# kotosub

[![Python 3.11-3.14](https://img.shields.io/badge/python-3.11--3.14-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Formats: ASS | SRT | LRC | VTT](https://img.shields.io/badge/formats-ASS%20%7C%20SRT%20%7C%20LRC%20%7C%20VTT-orange)](#what-it-does)
[![Local-First](https://img.shields.io/badge/privacy-local--first-purple)](#quick-start--nsfw---nsfw-with-video-or-asmr)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/skogkatt)

**English** | [简体中文](README.zh-Hans.md) | [繁體中文](README.zh-Hant.md) | [日本語](README.ja.md)

**Local Japanese subtitle generator for video, movies, audio, and ASMR.**

`kotosub` turns Japanese media (`.mkv`, `.mp4`, `.wav`, `.flac`, `.mp3`, or existing `.srt`/`.ass` subtitles) into clean, verified `.ass`, `.srt`, `.lrc`, and `.vtt` subtitles—fully locally on your own machine.

### What It Does

- **Video, movies, and multi-track ASMR folders:** Run on a single movie/episode or an entire folder of audio tracks. Video mode outputs `.ass` and `.srt` (auto-matching video resolution); ASMR mode outputs `.lrc` and `.vtt` with whisper-safe audio filtering and stereo/binaural channel handling (`mono_mix`, `left`, `right`, `dual_merge`).
- **Private local-only NSFW mode (`--nsfw`):** Works with both `--mode video` and `--mode asmr`. Locks translation strictly to your local server (never sends text to cloud APIs), checks that your local model won't refuse before starting, filters repetitive breathing/moan transcription loops (`--vocalization-policy`), and deletes temporary extracted WAVs as soon as transcription finishes.
- **Multi-language & bilingual output:** Supports Simplified Chinese (`zh-Hans` / `cn`), Traditional Chinese (`zh-Hant` / `tw`), Hong Kong Chinese (`zh-HK` / `hk`), English (`en`), and Japanese-only transcripts (`ja` / `jp`), with optional bilingual or separate Japanese tracks (`--source-track [off|bilingual|separate]`).
- **Custom glossaries / character names (`-b`):** Stack one or more YAML/TOML glossary files to fix recurring transcription mistakes and enforce exact character names or terms across episodes.
- **Fast re-translation & resume:** Transcriptions are saved in `.kotosub_cache/`, so you can fix names, switch target languages, or change output formats with `kotosub retranslate` without transcribing the audio again. Interrupted translations automatically resume from saved checkpoints.
- **Automatic sanity checks & audit reports:** Runs a quick health check before long jobs, verifies every translated line (missing lines, leftover Japanese kana, Simplified/Traditional script mixing, reading speed, glossary terms, and AI refusals), and writes a `*.report.json` beside every output so you know which lines (if any) need a quick glance.
- **Lightweight core:** Core install is pure Python (`3.11–3.14`). Speech recognition (`faster-whisper` / CUDA) and vocal separation (`demucs` / `audio-separator`) are optional extras, and translation connects to any OpenAI-compatible local server (`llama-server`, Ollama, LM Studio, or vLLM).

---

## Which Models Should I Pick?

| Use Case | Recommended Speech Model (ASR) | Recommended Local Translation LLM | Recommended Flags / Notes |
| :--- | :--- | :--- | :--- |
| **Video, Anime, Movies & Large Files (30–120+ min)** | `large-v3-turbo` (`faster-whisper`) | `Qwen3-8B` (8 GB GPU) or `Qwen3-14B` (12–16 GB GPU) | `--mode video --separator none` (add `[whisper-cuda]` on NVIDIA GPUs for ~15–20× faster transcription; enable `2pass` separation only for very loud BGM) |
| **Normal ASMR / Soft Voice** | `anime-whisper` (or `large-v3-turbo`) | `Qwen3-8B` or `Qwen3-14B` | `--mode asmr` (keeps `separator = "none"` so whispers stay intact) |
| **NSFW ASMR / Whispered Intimate Audio** | `anime-whisper` | `Huihui-Qwen3-8B-abliterated-v2` *(all languages)* or `Huihui-HY-MT1.5-7B-abliterated` *(`zh-Hans` / `en` with `llama-server`)* | `--mode asmr --nsfw` (`anime-whisper` catches quiet/intimate speech that `large-v3-turbo` drops) |
| **NSFW Video** | `anime-whisper` *(quiet/breathy)* or `large-v3-turbo` *(normal dialogue)* | `Huihui-Qwen3-8B-abliterated-v2` (8–10 GB) or `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` (10–12 GB) | `--mode video --nsfw` (local-only lock, defaults to `separator = "none"`) |
| **CPU-only / Low VRAM (4–6 GB GPU)** | `large-v3-turbo` *(CPU `int8`)* | `Qwen3-4B` *(all languages)* or `HY-MT1.5-1.8B` *(`zh-Hans` / `en` with `llama-server`)* | `--preset lite-cpu` (`separator = "none"`) |
| **High Quality (16–24 GB GPU / 32 GB+ Mac)** | `large-v3-turbo` *(video)* or `anime-whisper` *(ASMR)* | `Qwen3-14B`, `Qwen3-30B-A3B`, `Qwen3-32B`, or `Gemma-4-26B-A4B` | `--preset quality-16gb` or `--preset max-24gb` |

> **Why are `TranslateGemma` and `Sakura` not listed?**
> `TranslateGemma`'s chat template rejects system prompts and structured JSON batches, and `Sakura` fine-tunes are trained for fixed plain-text prompts rather than strict JSON subtitle batches. Stick to the tested models listed above (and in the [Model Reference](#model-reference) below) for reliable results.

---

## System Requirements

- **OS:** Windows 10/11, macOS (Apple Silicon or Intel), or Linux
- **Python:** `3.11–3.14` (`>=3.11,<3.15`, handled automatically by `uv`)
- **Package runner:** [`uv`](https://docs.astral.sh/uv/)
- **FFmpeg (`ffmpeg` + `ffprobe`):** Required for video/audio inputs (optional if translating `.srt`/`.ass` files only)
- **Windows Visual C++ Redistributable (x64):** Required on fresh Windows systems if using local `faster-whisper` (`ctranslate2.dll`)
- **Local LLM server (for translation):** Any OpenAI-compatible server—[`llama-server`](https://github.com/ggml-org/llama.cpp) (recommended), [Ollama](https://ollama.com/), [LM Studio](https://lmstudio.ai/), or vLLM (not needed if using `-t ja`)
- **Disk space:** A few MB for `kotosub`, plus **~5–25 GB** for the local speech/LLM models you choose to download.

---

## Installation

### 1. Prerequisites

1. **Install `uv`:**

   ```powershell
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Install `ffmpeg` (includes `ffprobe`):**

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

3. **Windows only (for `faster-whisper`):** Install the **Microsoft Visual C++ Redistributable (x64)** so `ctranslate2.dll` loads cleanly on fresh Windows machines:

   ```powershell
   winget install Microsoft.VCRedist.2015+.x64
   ```

   *(Or download from [aka.ms/vs/17/release/vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe).)*

4. **Install a local LLM server:**
   - **Recommended:** [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama-server`) — supports strict JSON schema grammar enforcement, KV cache quantization, Flash Attention, and per-request `enable_thinking = false`.
   - **Alternatives:** [Ollama](https://ollama.com/) (`http://127.0.0.1:11434/v1`), [LM Studio](https://lmstudio.ai/) (`http://127.0.0.1:1234/v1`), or vLLM.

5. **Optional — Vocal separator (for noisy music/BGM videos only):**

   ```bash
   # Broad hardware / Mac / 8 GB GPU
   uv tool install demucs

   # Top vocal quality for 12-24 GB GPUs / Apple Silicon
   uv tool install "audio-separator[gpu]"
   ```

   *(Skip this for ASMR, quiet dialogue, or if you prefer `--separator none`.)*

### 2. Install `kotosub`

Pick the install variant that matches your hardware. Always pass `--python "<3.15"` so `uv` uses Python 3.11–3.14 on machines where `uv` would otherwise pull Python 3.15:

```bash
# Windows / Linux with NVIDIA GPU (recommended: bundles CUDA 12 + cuDNN 9 for fast GPU transcription)
uv tool install --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"

# macOS / CPU / systems with CUDA already on PATH (auto-falls back to CPU int8 if CUDA DLLs are missing)
uv tool install --python "<3.15" "kotosub[whisper] @ git+https://github.com/SkogkattL/kotosub.git"

# Pure-Python core only (for translating existing .srt/.ass files or external HTTP ASR servers)
uv tool install --python "<3.15" "git+https://github.com/SkogkattL/kotosub.git"
```

Verify the install:

```bash
kotosub --version
kotosub --help
```

---

## Quick Start — Video & Normal ASMR

### 1. Create a starter config and glossary

```bash
# Video / anime / movies (8-10 GB GPU or 16 GB Mac)
kotosub init --preset balanced-8gb -t zh-Hans

# ASMR / audio album folder (outputs .lrc + .vtt, disables vocal separator)
kotosub init --mode asmr --preset balanced-8gb -t zh-Hans
```

Available presets: `lite-cpu`, `balanced-8gb`, `quality-16gb`, `max-24gb`. All presets default to in-process `faster-whisper` (`large-v3-turbo`) and Qwen3 with thinking disabled.

> **For ASMR audio:** Open `kotosub.toml` and set `model = "anime-whisper"` under `[asr]` for better whispered and close-mic Japanese recognition (`kotosub` resolves `"anime-whisper"` automatically).

### 2. Start your local LLM server

Launch `llama-server` with `--alias` matching `[llm.local].model` in `kotosub.toml`. Use `-np 1 -ctk q8_0 -ctv q8_0 -fa on` on 8–10 GB GPUs so `llama-server` and `faster-whisper` fit comfortably in VRAM together:

```bash
llama-server \
  -m /path/to/Qwen3-8B-Q5_K_M.gguf \
  --alias Qwen3-8B \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 4096 \
  -np 1 -ngl 99 -fa on \
  -ctk q8_0 -ctv q8_0
```

> **Qwen3 / Qwen3.5 & Gemma 4:** Keep `chat_template_kwargs = { enable_thinking = false }` under `[llm.local.extra_body]` (written automatically by `kotosub init`) so thinking tokens don't slow down translation or leak into output. Pass `--jinja` on older `llama-server` builds if needed.

### 3. Check your setup

```bash
# Check ffmpeg, separator, ASR, LLM server, and model settings
kotosub doctor

# Quick pre-flight check (or pass a media file to test real audio)
kotosub smoketest --mode fast -b binding.yaml
```

### 4. Generate subtitles

```bash
# Single video or movie (pass --separator none if you didn't install demucs/audio-separator)
kotosub run movie.mkv --separator none -b binding.yaml -t zh-Hans

# Bilingual subtitles (target language + Japanese) with OP/ED lyrics timing
kotosub run episode04.mkv \
  --separator none \
  -b series.yaml -b ep04.yaml \
  -t zh-Hant \
  --source-track bilingual \
  --lyrics-range 01:30-03:00 \
  --lyrics-range 22:10-23:40

# Entire ASMR album folder -> .lrc, .vtt, and reports for every track
kotosub run ./voice_album --mode asmr -b character.yaml -t zh-Hans

# Re-translate immediately from cached transcription (new language or updated glossary, skips ASR)
kotosub retranslate movie.mkv -b fixed_names.yaml -t en -f srt

# Translate an existing Japanese subtitle file directly (skips FFmpeg and ASR)
kotosub run episode04.ja.srt -b series.yaml -t zh-HK -f ass

# Japanese transcript only (no LLM server required)
kotosub run episode04.mkv --separator none -t ja
```

---

## Quick Start — NSFW (`--nsfw` with `video` or `asmr`)

Adding `--nsfw` (or setting `nsfw = true` in `kotosub.toml`) enables:
- **Strict local-only lock:** Force-disables any cloud/frontier fallback so private audio/text never leaves your PC.
- **Upfront refusal test:** Checks during pre-flight that your local model won't refuse or censor intimate dialogue before processing an entire album or movie.
- **Breathing/moan loop cleanup:** Compacts repetitive vocalization loops by default (`--vocalization-policy [drop|compact|keep]`), tunable later via `kotosub retranslate` without re-transcribing.
- **Temporary audio cleanup:** Deletes extracted temp WAVs as soon as the `.asr.json` cache is saved, and defaults `--mode video --nsfw` to `separator = "none"` so quiet live speech isn't stripped.

### Step-by-step NSFW setup

1. **Generate an NSFW config:**

   ```bash
   # 8-10 GB GPU (selects Huihui-Qwen3-8B-abliterated-v2; works for zh-Hans, zh-Hant, zh-HK, en)
   kotosub init --mode asmr --nsfw --preset balanced-8gb -t zh-Hans

   # 10-24 GB GPU (selects Qwen3.5-9B-Uncensored-HauhauCS-Aggressive; zh-HK uses Huihui-Qwen3-8B-abliterated-v2)
   kotosub init --mode asmr --nsfw --preset quality-16gb -t en
   ```

   For ASMR / whispered NSFW audio, set `model = "anime-whisper"` under `[asr]` in `kotosub.toml`—`large-v3-turbo` often drops quiet intimate speech, whereas `anime-whisper` catches it cleanly.

2. **Start `llama-server` with an uncensored/abliterated model:**

   ```bash
   llama-server \
     -m /path/to/Huihui-Qwen3-8B-abliterated-v2-Q6_K.gguf \
     --alias Huihui-Qwen3-8B-abliterated-v2 \
     --host 127.0.0.1 --port 8080 \
     --ctx-size 4096 \
     -np 1 -ngl 99 -fa on \
     -ctk q8_0 -ctv q8_0
   ```

   *(If you prefer `Huihui-HY-MT1.5-7B-abliterated` for `zh-Hans` or `en`, point `-m` and `--alias` at it and update `[llm.local].model` in `kotosub.toml`—`kotosub` automatically enforces strict JSON schema grammar on `llama-server`.)*

3. **Verify zero refusals, then run:**

   ```bash
   kotosub doctor --mode asmr --nsfw
   kotosub smoketest ./asmr_album --profile asmr --nsfw --mode full

   # Full ASMR NSFW folder
   kotosub run ./asmr_album --mode asmr --nsfw -t zh-Hans

   # Single NSFW video
   kotosub run clip01.mp4 --mode video --nsfw -t zh-Hans

   # Re-run with a different vocalization policy (instant, reuses saved ASR)
   kotosub retranslate ./asmr_album/01.wav --mode asmr --nsfw --vocalization-policy drop
   ```

---

## Model Reference

You can browse and filter the built-in catalog from the CLI anytime:

```bash
kotosub models --vram 8
kotosub models --domain nsfw
kotosub models --stage asr
kotosub models --stage llm -t zh-HK --json
```

### Hardware Presets (`kotosub init --preset <name>`)

| Preset | Target Machine | Default ASR | Default Normal LLM (`batch_size`) | Default `--nsfw` LLM |
| :--- | :--- | :--- | :--- | :--- |
| `lite-cpu` | CPU-only / 8 GB RAM | `faster-whisper` (`large-v3-turbo`) | `Qwen3-4B` (`12`) | `Huihui-Qwen3-8B-abliterated-v2` |
| `balanced-8gb` | 8–10 GB GPU / 16 GB Mac | `faster-whisper` (`large-v3-turbo`) | `Qwen3-8B` (`16`) | `Huihui-Qwen3-8B-abliterated-v2` |
| `quality-16gb` | 12–16 GB GPU / 32 GB Mac | `faster-whisper` (`large-v3-turbo`) | `Qwen3-14B` (`25`) | `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` |
| `max-24gb` | 24 GB GPU / 36 GB+ Mac | `faster-whisper` (`large-v3-turbo`) | `Qwen3-30B-A3B` (`30`) | `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` |

### Normal Translation LLMs

| Model ID | Est. VRAM | Best For | Targets | Batch (Rec / Max) | Notes |
| :--- | ---: | :--- | :--- | :---: | :--- |
| `Qwen3-4B` | 3.0 GB | CPU / 4–6 GB GPU / 8 GB Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 12 / 20 | Compact Apache 2.0 default; set `enable_thinking = false`. |
| `Qwen3-8B` | 4.6 GB | **8 GB GPU / movies & large files** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 16 / 30 | Reliable 8 GB default across all Chinese variants and English; set `enable_thinking = false`. |
| `Qwen3-14B` | 8.3 GB | **12–16 GB GPU / long movies** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 25 / 35 | Top mid-range default for large batches and strict glossaries; set `enable_thinking = false`. |
| `Qwen3-30B-A3B` | 18.0 GB | 24 GB GPU / 36 GB+ Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 30 / 40 | Fast MoE with high dialogue quality; set `enable_thinking = false`. |
| `Qwen3-32B` | 19.0 GB | 24 GB GPU / 36 GB+ Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 30 / 40 | Dense local quality ceiling; set `enable_thinking = false`. |
| `Gemma-4-26B-A4B` | 18.0 GB | 24 GB GPU / 32–36 GB Mac | `en`, `zh-Hant`, `zh-HK`, `zh-Hans` | 30 / 40 | Fast MoE (~3.8B active params), strong English & Traditional Chinese; set `enable_thinking = false` (use `--jinja` on `llama-server`). |
| `HY-MT1.5-1.8B` | 2.0 GB | Ultra-light CPU / 4 GB GPU | `zh-Hans`, `en` | 12 / 20 | Dedicated MT model; requires a server with `json_schema` support (`llama-server`/vLLM). Use Qwen3 for `zh-Hant`/`zh-HK`. |
| `HY-MT1.5-7B` | 5.0 GB | 8 GB GPU (`zh-Hans` / `en` only) | `zh-Hans`, `en` | 16 / 25 | Fast MT model; requires `json_schema` support (`llama-server`/vLLM). Use Qwen3 for `zh-Hant`/`zh-HK`. |

### NSFW / Uncensored Translation LLMs

| Model ID | Est. VRAM / Quant | Best For | Targets | Batch (Rec / Max) | Notes |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `Huihui-Qwen3-8B-abliterated-v2` | 7.0 GB *(Q5_K_M / Q6_K)* | **Best all-around NSFW (8–10 GB GPU)** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 16 / 30 | Most reliable uncensored model for strict JSON across every language; set `enable_thinking = false`. |
| `Huihui-HY-MT1.5-7B-abliterated` | 6.0 GB *(Q5_K_M / Q6_K)* | **Compact NSFW ASMR (`zh-Hans` / `en`)** | `zh-Hans`, `en` | 16 / 25 | Fast, zero-refusal MT model; requires `llama-server` / vLLM `json_schema` grammar. Use `Huihui-Qwen3` for `zh-Hant`/`zh-HK`. |
| `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` | 7.5 GB *(Q4_K_M / Q5_K_M)* | **Higher-capacity NSFW (10–16 GB GPU)** | `zh-Hans`, `zh-Hant`, `en` | 16 / 30 | Strong contextual JA→EN and Chinese with zero refusals; set `enable_thinking = false`. |

### Speech Recognition (ASR) Models

| Model ID | Backend | Est. VRAM | Best For | Notes |
| :--- | :--- | ---: | :--- | :--- |
| `faster-whisper-large-v3-turbo` | `faster-whisper` | 3.0 GB | **Video, movies, anime & large files** | Fast, accurate word-level timestamps (`large-v3-turbo`). With `[whisper-cuda]`, transcribes an 80-minute movie in ~2 minutes on an RTX 3080. |
| `anime-whisper` | `faster-whisper` | 2.5 GB | **ASMR, NSFW & whispered dialogue** | Resolves automatically to `quantumcookie/anime-whisper-ct2`. Catches quiet/intimate speech that `large-v3-turbo` drops; uses Silero VAD utterance chunking automatically. |
| `kotoba-whisper-v2` | `faster-whisper` | 2.5 GB | Fast Japanese dialogue | Resolves automatically to `kotoba-tech/kotoba-whisper-v2.0-faster`; uses Silero VAD utterance chunking automatically. |
| `Qwen3-ASR-0.6B` / `1.7B` *(Advanced)* | `qwen3-asr-http` | 2.0–5.0 GB | Linux HTTP ASR server | Stock `vllm serve` returns text without word timestamps unless paired with a `Qwen3-ForcedAligner-0.6B` wrapper and `--served-model-name`. |

---

## Troubleshooting & Q&A

**Q: Installation fails on Windows with Python 3.15 / `onnxruntime` has no wheel.**
Pass `--python "<3.15"` (or `--python 3.13`) to `uv tool install`. On fresh Windows systems without Python installed, `uv` may otherwise download Python 3.15 before reading `kotosub`'s version pin.

**Q: `faster-whisper` fails with `ctranslate2.dll` / `DLL load failed` on Windows.**
Install the Microsoft Visual C++ Redistributable (x64):
```powershell
winget install Microsoft.VCRedist.2015+.x64
```

**Q: I have an NVIDIA GPU, why did `faster-whisper` say `cublas64_12.dll not found; falling back to CPU (int8)`?**
The plain `kotosub[whisper]` extra doesn't include CUDA runtime DLLs, so `kotosub` falls back to CPU `int8` instead of crashing. To run transcription on your NVIDIA GPU without installing the full CUDA Toolkit, install the CUDA extra instead:
```bash
uv tool install --force --reinstall --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"
```

**Q: `kotosub` finished with `exit code 2 (FLAGGED)` — did it fail?**
No—all your subtitle files were written normally. Exit code `2` simply means at least one line triggered a QA flag (for example, low speech-recognition confidence on a quiet whisper, a fast reading-speed line, or a leftover Japanese character). Open the `*.report.json` next to your subtitles to inspect the exact lines and timestamps.

**Q: Why did `large-v3-turbo` skip quiet or whispered lines in my ASMR / NSFW file?**
Standard Whisper models often suppress very quiet, breathy, or intimate audio. Switch to `model = "anime-whisper"` under `[asr]` in `kotosub.toml`, use `--mode asmr`, and keep `separator = "none"`.

**Q: Why does `smoketest` show `WARN_ASR_NO_WORD_TIMESTAMPS` when using `anime-whisper` or `kotoba-whisper-v2`?**
Those distilled Japanese models don't have word-level alignment heads, so `kotosub` automatically uses Silero VAD to produce clean per-utterance timestamps instead. The warning is harmless—set `word_timestamps = false` under `[asr]` if you want to silence it.

**Q: My video run fails pre-flight with `ERR_SEPARATOR_NOT_FOUND`.**
The `balanced-8gb` / `quality-16gb` / `max-24gb` video presets default to `separator = "2pass"`, which looks for `demucs` or `audio-separator`. Either pass `--separator none` (fast and works well for most anime/movies with `large-v3-turbo`) or install `uv tool install demucs`.

**Q: `Qwen3` or `Gemma-4` is very slow or fails with `ERR_LLM_THINK_LEAK`.**
Make sure thinking mode is turned off in `kotosub.toml`:
```toml
[llm.local.extra_body]
chat_template_kwargs = { enable_thinking = false }
```
On older `llama-server` builds, also pass `--jinja` when launching `llama-server`.

**Q: `kotosub doctor` says `model '...' not listed in /v1/models` or `ERR_LLM_UNREACHABLE`.**
Check that your local LLM server is running on the same port as `[llm.local].base_url` (default `http://127.0.0.1:8080/v1`) and that the server's `--alias` (or Ollama model tag) matches `[llm.local].model` in `kotosub.toml`.

**Q: `llama-server` + `faster-whisper` runs out of VRAM on an 8–10 GB GPU.**
Start `llama-server` with `-np 1 -ctk q8_0 -ctv q8_0 -fa on` (limits KV cache to a single slot and saves ~1 GB+ VRAM), use a Q5/Q6 7B–8B GGUF, or switch `kotosub` to `[whisper]` (CPU `int8` ASR while the LLM uses the GPU).

**Q: My local LLM refuses adult/intimate dialogue (`ERR_LLM_REFUSAL`).**
Switch to an uncensored/abliterated local model (`Huihui-Qwen3-8B-abliterated-v2`, `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive`, or `Huihui-HY-MT1.5-7B-abliterated` for `zh-Hans`/`en`) and pass `--nsfw`.

**Q: How do I fix character names or translate into another language without re-running slow transcription?**
Use `kotosub retranslate`—it reuses the saved `.asr.json` transcript in `.kotosub_cache/`:
```bash
kotosub retranslate movie.mkv -b updated_names.yaml -t en --no-resume
```

**Q: Can I script `kotosub` from a GUI or batch tool?**
Yes. Human logs and tables always go to `stderr`; `stdout` stays empty unless you pass `--json-events` (structured NDJSON progress events) or `--json` on `kotosub models`.

---

## Exit Codes

| Exit Code | Meaning |
| ---: | :--- |
| `0` | Success — subtitles and `*.report.json` written with 0 flagged lines. |
| `2` | Completed with flags — subtitles and `*.report.json` written; check report for flagged lines. |
| `10` | Configuration, CLI argument, or glossary schema error. |
| `15` | Pre-flight smoke test failed (aborted before processing; smoke test report written). |
| `20` | Media, FFmpeg, subtitle parsing, or vocal separator error. |
| `30` | Speech recognition (ASR) error or missing ASR cache on `retranslate`. |
| `40` | Translation LLM server unreachable, auth error, or request failure. |
| `1` | Unexpected internal error or user interrupt. |

---

## Updating & Uninstalling

### Updating

```bash
# Reinstall latest version (pick [whisper-cuda], [whisper], or core)
uv tool install --force --reinstall --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"
```

### Uninstalling

1. Remove CLI tools:
   ```bash
   uv tool uninstall kotosub
   # Optional separators if installed:
   uv tool uninstall demucs
   uv tool uninstall audio-separator
   ```
2. Delete project files in folders where you ran `kotosub`: `.kotosub_cache/`, `kotosub.toml`, `binding.yaml`, and `*.report.json` / `*.smoketest.report.*`.
3. Remove global config/cache folders if present:
   - **Windows:** `%LOCALAPPDATA%\kotosub` (and `%APPDATA%\kotosub`)
   - **macOS:** `~/Library/Application Support/kotosub`
   - **Linux:** `~/.config/kotosub`
4. Optional — delete cached model weights under `~/.cache/huggingface` (`%USERPROFILE%\.cache\huggingface` on Windows), your local `.gguf` folder, or `uv cache clean`.

---

## Development

```bash
git clone https://github.com/SkogkattL/kotosub.git
cd kotosub
uv sync --dev
uv run pytest -v
uv run mypy --strict src tests
uv run ruff check src tests
```

---

## Support

If `kotosub` saves you time, you can buy me a coffee on [Ko-fi](https://ko-fi.com/skogkatt).

---

## License

**MIT** ([LICENSE](LICENSE)) — free for personal and commercial use. `kotosub` does not bundle AI model weights; check the license of whichever local ASR/LLM models you choose to run.
