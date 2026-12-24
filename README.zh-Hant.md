# kotosub

[![Python 3.11-3.14](https://img.shields.io/badge/python-3.11--3.14-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Formats: ASS | SRT | LRC | VTT](https://img.shields.io/badge/formats-ASS%20%7C%20SRT%20%7C%20LRC%20%7C%20VTT-orange)](#核心功能)
[![Local-First](https://img.shields.io/badge/privacy-local--first-purple)](#快速上手--nsfw-模式--nsfw-搭配-video-或-asmr)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/skogkatt)

[English](README.md) | [简体中文](README.zh-Hans.md) | **繁體中文** | [日本語](README.ja.md)

**專為影片、電影、音訊與 ASMR 打造的本機日語字幕產生工具。**

`kotosub` 能將日語媒體（`.mkv`、`.mp4`、`.wav`、`.flac`、`.mp3` 或現有 `.srt`/`.ass` 字幕）完全在本機端轉換為經過驗證的 `.ass`、`.srt`、`.lrc` 與 `.vtt` 字幕。

### 核心功能

- **支援影片、電影與多音軌 ASMR 資料夾：** 支援單一影片或整個音訊專輯資料夾。影片模式輸出 `.ass` 與 `.srt`（自動符合影片解析度）；ASMR 模式輸出 `.lrc` 與 `.vtt`，內建耳語安全濾波與立體聲／雙耳音訊聲道處理（`mono_mix`、`left`、`right`、`dual_merge`）。
- **純本機隱私 NSFW 模式（`--nsfw`）：** 可同時搭配 `--mode video` 與 `--mode asmr`。強制鎖定本機模型（絕不外傳雲端 API），執行前先檢查模型是否拒答，自動整理重複呼吸／喘息辨識迴圈（`--vocalization-policy`），並在儲存語音辨識快取後自動刪除暫存 WAV 檔。
- **多語言與雙語字幕：** 支援台灣正體中文（`zh-Hant` / `tw`）、香港繁體中文（`zh-HK` / `hk`）、簡體中文（`zh-Hans` / `cn`）、英文（`en`）及純日語原文（`ja` / `jp`），支援單語、雙語字幕或獨立日語軌（`--source-track [off|bilingual|separate]`）。
- **自訂術語表與角色譯名（`-b`）：** 可疊加多個 YAML/TOML 術語表，修正語音辨識常見誤字並統一全集角色與專有名詞譯法。
- **極速重譯與斷點續傳：** 語音辨識結果自動保存在 `.kotosub_cache/` 中。修改人名、切換語言或格式時，執行 `kotosub retranslate` 即可立即重譯，不必重新辨識音訊；中斷的翻譯也會自動從檢查點接續。
- **執行前預檢與自動品管報告：** 長任務開始前先做快速健康檢查；翻譯後逐句檢查漏譯、殘留假名、簡繁混雜、閱讀速度超標、術語遺漏與模型拒答，並在字幕旁輸出 `*.report.json` 方便快速覆核。
- **輕量純 Python 核心：** 核心安裝僅依賴純 Python（`3.11–3.14`）。本機語音辨識（`faster-whisper` / CUDA）與人聲分離（`demucs` / `audio-separator`）皆為選用套件；翻譯可銜接任何 OpenAI 相容本機伺服器（`llama-server`、Ollama、LM Studio 或 vLLM）。

---

## 模型怎麼選？

| 使用情境 | 推薦語音辨識模型（ASR） | 推薦本機翻譯模型（LLM） | 建議參數／說明 |
| :--- | :--- | :--- | :--- |
| **影片、動畫、電影與大型檔案（30–120+ 分鐘）** | `large-v3-turbo`（`faster-whisper`） | `Qwen3-8B`（8 GB 顯卡）或 `Qwen3-14B`（12–16 GB 顯卡） | `--mode video --separator none`（NVIDIA 顯卡安裝 `[whisper-cuda]` 可提速約 15–20 倍；僅在背景音樂極吵時啟用 `2pass` 人聲分離） |
| **一般 ASMR / 輕聲耳語** | `anime-whisper`（或 `large-v3-turbo`） | `Qwen3-8B` 或 `Qwen3-14B` | `--mode asmr`（預設 `separator = "none"`，避免耳語被濾掉） |
| **NSFW ASMR / 親密耳語音訊** | `anime-whisper` | `Huihui-Qwen3-8B-abliterated-v2` *（繁／港／簡／英全支援）* 或 `Huihui-HY-MT1.5-7B-abliterated` *（限 `zh-Hans` / `en`，需 `llama-server`）* | `--mode asmr --nsfw`（`anime-whisper` 能準確辨識一般 Whisper 容易漏掉的輕聲與親密對白） |
| **NSFW 影片** | `anime-whisper` *（輕聲氣音多）* 或 `large-v3-turbo` *（一般對白）* | `Huihui-Qwen3-8B-abliterated-v2`（8–10 GB）或 `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive`（10–12 GB） | `--mode video --nsfw`（鎖定純本機，預設關閉人聲分離） |
| **純 CPU / 低 VRAM（4–6 GB）** | `large-v3-turbo` *（CPU `int8`）* | `Qwen3-4B` *（全語言）* 或 `HY-MT1.5-1.8B` *（限 `zh-Hans` / `en`，需 `llama-server`）* | `--preset lite-cpu`（`separator = "none"`） |
| **高品質（16–24 GB 顯卡 / 32 GB+ Mac）** | `large-v3-turbo` *（影片）* 或 `anime-whisper` *（ASMR）* | `Qwen3-14B`、`Qwen3-30B-A3B`、`Qwen3-32B` 或 `Gemma-4-26B-A4B` | `--preset quality-16gb` 或 `--preset max-24gb` |

> **為什麼沒有列出 `TranslateGemma` 和 `Sakura`？**
> `TranslateGemma` 的對話範本不支援 `system` 系統提示詞與結構化 JSON 批次輸入；`Sakura` 微調模型則是針對固定純文字提示詞訓練的，並不適合嚴格的 JSON 字幕批次格式。為獲得穩定結果，建議直接使用上表推薦的模型（或參閱下方[模型參考](#模型參考)中經驗證的模型）。

---

## 系統需求

- **作業系統：** Windows 10/11、macOS（Apple Silicon 或 Intel）或 Linux
- **Python：** `3.11–3.14`（`>=3.11,<3.15`，透過 `uv` 自動管理）
- **套件工具：** [`uv`](https://docs.astral.sh/uv/)
- **FFmpeg（`ffmpeg` + `ffprobe`）：** 處理影片／音訊時必需（僅翻譯 `.srt`/`.ass` 時可省略）
- **Windows Visual C++ 執行階段（x64）：** 全新 Windows 使用本機 `faster-whisper`（`ctranslate2.dll`）時必需
- **本機 LLM 伺服器：** 任何 OpenAI 相容伺服器——推薦 [`llama-server`](https://github.com/ggml-org/llama.cpp)，亦可搭配 [Ollama](https://ollama.com/)、[LM Studio](https://lmstudio.ai/) 或 vLLM（`-t ja` 時不需要 LLM）
- **磁碟空間：** `kotosub` 本體僅數 MB，本機語音與翻譯模型權重約需 **5–25 GB**。

---

## 安裝步驟

### 1. 前置軟體

1. **安裝 `uv`：**

   ```powershell
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **安裝 `ffmpeg`（內含 `ffprobe`）：**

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

3. **僅 Windows（使用 `faster-whisper` 時）：** 安裝 **Microsoft Visual C++ Redistributable (x64)** 以確保 `ctranslate2.dll` 正常載入：

   ```powershell
   winget install Microsoft.VCRedist.2015+.x64
   ```

   *（或直接下載 [aka.ms/vs/17/release/vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe)。）*

4. **安裝本機 LLM 伺服器：**
   - **推薦：** [`llama.cpp`](https://github.com/ggml-org/llama.cpp)（`llama-server`），原生支援嚴格 `json_schema` 語法約束、KV 快取量化、Flash Attention 以及依請求關閉思考模式（`enable_thinking = false`）。
   - **其他選項：** [Ollama](https://ollama.com/)（`http://127.0.0.1:11434/v1`）、[LM Studio](https://lmstudio.ai/)（`http://127.0.0.1:1234/v1`）或 vLLM。

5. **選用——人聲分離器（僅背景音樂極吵的影片需要）：**

   ```bash
   # 泛用推薦（8 GB 顯卡 / Mac）
   uv tool install demucs

   # 最高人聲分離品質（12-24 GB 顯卡 / Apple Silicon）
   uv tool install "audio-separator[gpu]"
   ```

   *（ASMR、輕聲對白或使用 `--separator none` 時不需要安裝。）*

### 2. 安裝 `kotosub`

依硬體選擇安裝版本。請一律加上 `--python "<3.15"`，避免 `uv` 在全新電腦上拉取尚未相容 `onnxruntime` 的 Python 3.15：

```bash
# Windows / Linux NVIDIA 顯卡（推薦：內含 CUDA 12 + cuDNN 9 套件，免安裝完整 CUDA Toolkit）
uv tool install --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"

# macOS / 純 CPU / 系統已設定 CUDA（缺少 CUDA DLL 時會自動回退 CPU int8）
uv tool install --python "<3.15" "kotosub[whisper] @ git+https://github.com/SkogkattL/kotosub.git"

# 純 Python 核心版（僅翻譯現有 .srt/.ass 字幕或外接 HTTP 語音辨識伺服器）
uv tool install --python "<3.15" "git+https://github.com/SkogkattL/kotosub.git"
```

確認安裝成功：

```bash
kotosub --version
kotosub --help
```

---

## 快速上手 — 影片與一般 ASMR

### 1. 建立設定檔與術語表範本

```bash
# 影片 / 動畫 / 電影（8-10 GB 顯卡或 16 GB Mac，台灣正體請用 zh-Hant，香港請用 zh-HK）
kotosub init --preset balanced-8gb -t zh-Hant

# ASMR / 音訊專輯資料夾（預設輸出 .lrc + .vtt，關閉人聲分離）
kotosub init --mode asmr --preset balanced-8gb -t zh-Hant
```

可用預設檔：`lite-cpu`、`balanced-8gb`、`quality-16gb`、`max-24gb`。所有預設皆使用內建 `faster-whisper`（`large-v3-turbo`）及已關閉思考模式的 Qwen3。

> **ASMR 建議：** 打開 `kotosub.toml`，將 `[asr]` 下的 `model` 改為 `"anime-whisper"`，對耳語與氣音的辨識效果更好（`kotosub` 會自動解析模型路徑）。

### 2. 啟動本機 LLM 伺服器

啟動 `llama-server` 並讓 `--alias` 與 `kotosub.toml` 中的 `[llm.local].model` 相符。8–10 GB 顯卡建議加上 `-np 1 -ctk q8_0 -ctv q8_0 -fa on` 以節省 VRAM 並與 `faster-whisper` 共存：

```bash
llama-server \
  -m /path/to/Qwen3-8B-Q5_K_M.gguf \
  --alias Qwen3-8B \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 4096 \
  -np 1 -ngl 99 -fa on \
  -ctk q8_0 -ctv q8_0
```

> **Qwen3 / Qwen3.5 與 Gemma 4：** 請維持 `[llm.local.extra_body]` 裡的 `chat_template_kwargs = { enable_thinking = false }`（`kotosub init` 會自動寫入），避免思考過程（`<think>` 標籤）拖慢速度或混入譯文輸出。舊版 `llama-server` 需加上 `--jinja`。

### 3. 檢查環境

```bash
# 檢查 ffmpeg、人聲分離器、語音辨識、LLM 伺服器與模型設定
kotosub doctor

# 執行快速預檢（亦可傳入實際媒體檔以測試音訊）
kotosub smoketest --mode fast -b binding.yaml
```

### 4. 產生字幕

```bash
# 單一影片或電影（未安裝人聲分離器時加上 --separator none）
kotosub run movie.mkv --separator none -b binding.yaml -t zh-Hant

# 雙語字幕（繁體中文 + 日語）並標定 OP/ED 歌詞區段
kotosub run episode04.mkv \
  --separator none \
  -b series.yaml -b ep04.yaml \
  -t zh-Hant \
  --source-track bilingual \
  --lyrics-range 01:30-03:00 \
  --lyrics-range 22:10-23:40

# 整個 ASMR 音訊資料夾 -> 每軌產出 .lrc、.vtt 與報告
kotosub run ./voice_album --mode asmr -b character.yaml -t zh-Hant

# 透過快取立即重譯（更換譯名或語言，不重跑語音辨識）
kotosub retranslate movie.mkv -b fixed_names.yaml -t zh-HK -f srt

# 直接翻譯現有日語字幕檔（略過 FFmpeg 與語音辨識）
kotosub run episode04.ja.srt -b series.yaml -t zh-HK -f ass

# 僅產生日語原文時間軸（不需啟動 LLM 伺服器）
kotosub run episode04.mkv --separator none -t ja
```

---

## 快速上手 — NSFW 模式（`--nsfw` 搭配 `video` 或 `asmr`）

加上 `--nsfw`（或在 `kotosub.toml` 設定 `nsfw = true`）會自動啟用：
- **嚴格純本機鎖定：** 強制停用任何雲端備援 API，私密內容絕不離開本機。
- **預檢拒答測試：** 開始前先送出一句親密日語測試句，若模型拒答或說教立即停止。
- **呼吸／喘息迴圈整理：** 預設精簡重複的呼吸與喘息辨識（`--vocalization-policy [drop|compact|keep]`），後續可隨時透過 `kotosub retranslate` 重新調整，無須重新辨識音訊。
- **暫存音檔清理：** 儲存 `.asr.json` 後立即刪除暫存 WAV；`--mode video --nsfw` 預設關閉人聲分離以保留輕聲對白。

### 設定與執行步驟

1. **建立 NSFW 設定檔：**

   ```bash
   # 8-10 GB 顯卡（自動選用 Huihui-Qwen3-8B-abliterated-v2，支援繁／港／簡／英）
   kotosub init --mode asmr --nsfw --preset balanced-8gb -t zh-Hant

   # 10-24 GB 顯卡（自動選用 Qwen3.5-9B-Uncensored-HauhauCS-Aggressive；zh-HK 自動選用 Huihui-Qwen3-8B-abliterated-v2）
   kotosub init --mode asmr --nsfw --preset quality-16gb -t zh-Hant
   ```

   處理 ASMR / 輕聲 NSFW 音訊時，請在 `kotosub.toml` 將 `[asr].model` 設為 `"anime-whisper"`。

2. **啟動無審查／去除拒絕限制（abliterated）的本機模型：**

   ```bash
   llama-server \
     -m /path/to/Huihui-Qwen3-8B-abliterated-v2-Q6_K.gguf \
     --alias Huihui-Qwen3-8B-abliterated-v2 \
     --host 127.0.0.1 --port 8080 \
     --ctx-size 4096 \
     -np 1 -ngl 99 -fa on \
     -ctk q8_0 -ctv q8_0
   ```

   *（翻譯繁體中文或香港繁體請優先使用 `Huihui-Qwen3-8B-abliterated-v2` 或 `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive`；若僅需簡中或英文，亦可使用 `Huihui-HY-MT1.5-7B-abliterated`，將 `-m`、`--alias` 指向該模型並更新 `kotosub.toml` 中的 `[llm.local].model` 即可，`kotosub` 會在 `llama-server` 上自動套用嚴格 JSON 語法約束。）*

3. **驗證無拒答後執行：**

   ```bash
   kotosub doctor --mode asmr --nsfw
   kotosub smoketest ./asmr_album --profile asmr --nsfw --mode full

   # 整個 NSFW ASMR 資料夾
   kotosub run ./asmr_album --mode asmr --nsfw -t zh-Hant

   # 單一 NSFW 影片
   kotosub run clip01.mp4 --mode video --nsfw -t zh-Hant

   # 切換喘息過濾策略重譯（直接沿用辨識快取）
   kotosub retranslate ./asmr_album/01.wav --mode asmr --nsfw --vocalization-policy drop
   ```

---

## 模型參考

可隨時從命令列依 VRAM、語言或領域篩選內建模型清單：

```bash
kotosub models --vram 8
kotosub models --domain nsfw
kotosub models --stage asr
kotosub models --stage llm -t zh-HK --json
```

### 硬體預設（`kotosub init --preset <name>`）

| 預設 | 適用硬體 | 預設 ASR | 預設一般 LLM（`batch_size`） | 預設 `--nsfw` LLM |
| :--- | :--- | :--- | :--- | :--- |
| `lite-cpu` | 純 CPU / 8 GB 記憶體 | `faster-whisper`（`large-v3-turbo`） | `Qwen3-4B`（`12`） | `Huihui-Qwen3-8B-abliterated-v2` |
| `balanced-8gb` | 8–10 GB 顯卡 / 16 GB Mac | `faster-whisper`（`large-v3-turbo`） | `Qwen3-8B`（`16`） | `Huihui-Qwen3-8B-abliterated-v2` |
| `quality-16gb` | 12–16 GB 顯卡 / 32 GB Mac | `faster-whisper`（`large-v3-turbo`） | `Qwen3-14B`（`25`） | `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` |
| `max-24gb` | 24 GB 顯卡 / 36 GB+ Mac | `faster-whisper`（`large-v3-turbo`） | `Qwen3-30B-A3B`（`30`） | `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` |

### 一般翻譯模型

| 模型 ID | 約估 VRAM | 最適合 | 支援語言 | 批次（建議／上限） | 備註 |
| :--- | ---: | :--- | :--- | :---: | :--- |
| `Qwen3-4B` | 3.0 GB | 純 CPU / 4–6 GB 顯卡 / 8 GB Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 12 / 20 | 輕量 Apache 2.0 模型；須設定 `enable_thinking = false`。 |
| `Qwen3-8B` | 4.6 GB | **8 GB 顯卡／電影與大型檔案** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 16 / 30 | 8 GB 顯卡首選，繁體／港繁／簡中／英文皆純淨穩定；須關閉思考模式。 |
| `Qwen3-14B` | 8.3 GB | **12–16 GB 顯卡／長篇電影** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 25 / 35 | 中高階首選，大批量與嚴格術語表現佳；須關閉思考模式。 |
| `Qwen3-30B-A3B` | 18.0 GB | 24 GB 顯卡 / 36 GB+ Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 30 / 40 | 高速 MoE 架構，長對話翻譯自然；須關閉思考模式。 |
| `Qwen3-32B` | 19.0 GB | 24 GB 顯卡 / 36 GB+ Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 30 / 40 | 稠密 32B 模型，本機翻譯品質上限；須關閉思考模式。 |
| `Gemma-4-26B-A4B` | 18.0 GB | 24 GB 顯卡 / 32–36 GB Mac | `en`, `zh-Hant`, `zh-HK`, `zh-Hans` | 30 / 40 | 高速 MoE（約 3.8B 啟用參數），英文與繁體中文自然流暢；須關閉思考模式並在 `llama-server` 加上 `--jinja`。 |
| `HY-MT1.5-1.8B` | 2.0 GB | 超輕量 CPU / 4 GB 顯卡 | `zh-Hans`, `en` | 12 / 20 | 專用翻譯模型，需 `llama-server`/vLLM 的 `json_schema` 支援；繁體中文／香港繁體請選 Qwen3。 |
| `HY-MT1.5-7B` | 5.0 GB | 8 GB 顯卡（限 `zh-Hans` / `en`） | `zh-Hans`, `en` | 16 / 25 | 快速專用翻譯模型，需 `json_schema` 支援；繁體中文／香港繁體請選 Qwen3。 |

### NSFW / 無審查翻譯模型

| 模型 ID | 約估 VRAM／量化 | 最適合 | 支援語言 | 批次（建議／上限） | 備註 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `Huihui-Qwen3-8B-abliterated-v2` | 7.0 GB *（Q5_K_M / Q6_K）* | **8–10 GB 顯卡 NSFW 首選** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 16 / 30 | 嚴格 JSON 最穩定、繁／港／簡／英全支援；須關閉思考模式。 |
| `Huihui-HY-MT1.5-7B-abliterated` | 6.0 GB *（Q5_K_M / Q6_K）* | **輕巧 NSFW ASMR（`zh-Hans` / `en`）** | `zh-Hans`, `en` | 16 / 25 | 速度快、零拒答，需搭配 `llama-server`/vLLM 的 `json_schema` 語法約束；繁體中文／香港繁體請改用 `Huihui-Qwen3`。 |
| `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` | 7.5 GB *（Q4_K_M / Q5_K_M）* | **10–16 GB 顯卡進階 NSFW** | `zh-Hans`, `zh-Hant`, `en` | 16 / 30 | 語境理解與日翻英／中文表達強、零拒答；須關閉思考模式。 |

### 語音辨識（ASR）模型

| 模型 ID | 後端 | 約估 VRAM | 最適合 | 備註 |
| :--- | :--- | ---: | :--- | :--- |
| `faster-whisper-large-v3-turbo` | `faster-whisper` | 3.0 GB | **影片、電影、動畫與大型檔案** | 速度快且具備詞級時間戳（`large-v3-turbo`）。搭配 `[whisper-cuda]` 在 RTX 3080 上約 2 分鐘即可完成 80 分鐘電影的語音辨識。 |
| `anime-whisper` | `faster-whisper` | 2.5 GB | **ASMR、NSFW 與輕聲耳語** | 自動解析為 `quantumcookie/anime-whisper-ct2`。能抓出 `large-v3-turbo` 容易漏掉的輕聲與親密台詞，自動以 Silero VAD 切分時間軸。 |
| `kotoba-whisper-v2` | `faster-whisper` | 2.5 GB | 快速日語對白 | 自動解析為 `kotoba-tech/kotoba-whisper-v2.0-faster`，同樣自動採用 Silero VAD 切分語句並產生時間軸。 |
| `Qwen3-ASR-0.6B` / `1.7B` *（進階）* | `qwen3-asr-http` | 2.0–5.0 GB | Linux HTTP 語音伺服器 | 原生 `vllm serve` 不輸出詞級時間戳，需另行搭配 `Qwen3-ForcedAligner-0.6B` 包裝與 `--served-model-name`。 |

---

## 常見問題（Q&A）

**Q：Windows 安裝時因 Python 3.15 缺少 `onnxruntime` 預編譯套件（wheel）而失敗？**
在 `uv tool install` 加上 `--python "<3.15"`（或 `--python 3.13`）。未預裝 Python 的全新 Windows 環境上，`uv` 否則可能會先自動下載 Python 3.15，忽略 `kotosub` 的版本限制。

**Q：Windows 執行 `faster-whisper` 出現 `ctranslate2.dll` / `DLL load failed`？**
請安裝 Microsoft Visual C++ Redistributable (x64)：
```powershell
winget install Microsoft.VCRedist.2015+.x64
```

**Q：我有 NVIDIA 顯卡，為什麼提示 `cublas64_12.dll not found; falling back to CPU (int8)`？**
基本版 `kotosub[whisper]` 不含 CUDA 動態函式庫，因此 `kotosub` 會安全回退到 CPU `int8` 避免當機。改裝 `[whisper-cuda]` 即可免安裝完整 CUDA Toolkit 直接跑 GPU 加速：
```bash
uv tool install --force --reinstall --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"
```

**Q：執行結束顯示 `exit code 2 (FLAGGED)`，代表失敗嗎？**
不是！所有字幕檔都已經完整輸出。退出碼 `2` 只是提醒你至少有一句帶有品管標記（例如極輕耳語辨識信心偏低、語速過快或殘留假名）。打開旁邊的 `*.report.json` 即可依時間戳查看。

**Q：為什麼 `large-v3-turbo` 在 ASMR / NSFW 中漏掉了輕聲台詞？**
一般 Whisper 模型常會忽略極輕的氣音或親密語句。請在 `kotosub.toml` 將 `[asr].model` 設為 `"anime-whisper"`，並搭配 `--mode asmr` 與 `separator = "none"`。

**Q：使用 `anime-whisper` 或 `kotoba-whisper-v2` 執行 `smoketest` 時顯示 `WARN_ASR_NO_WORD_TIMESTAMPS`？**
這兩個蒸餾模型不支援詞級時間戳對齊，`kotosub` 會自動以 Silero VAD 產生準確的逐句時間軸。此警告不影響使用；若想隱藏，可在 `[asr]` 設為 `word_timestamps = false`。

**Q：處理影片時出現 `ERR_SEPARATOR_NOT_FOUND`？**
`balanced-8gb` 等影片預設開啟了 `separator = "2pass"`（需要 `demucs` 或 `audio-separator`）。直接加上 `--separator none` 即可執行（多數動畫與電影搭配 `large-v3-turbo` 已足夠清楚），或執行 `uv tool install demucs`。

**Q：`Qwen3` 或 `Gemma-4` 速度極慢，或出現 `ERR_LLM_THINK_LEAK`？**
請確認 `kotosub.toml` 已關閉思考模式：
```toml
[llm.local.extra_body]
chat_template_kwargs = { enable_thinking = false }
```
舊版 `llama-server` 啟動時需加上 `--jinja`。

**Q：`kotosub doctor` 警告 `model '...' not listed in /v1/models` 或 `ERR_LLM_UNREACHABLE`？**
請確認本機 LLM 伺服器正在 `[llm.local].base_url`（預設 `http://127.0.0.1:8080/v1`）上運作，且 `--alias`（或 Ollama 模型名稱）與 `kotosub.toml` 的 `[llm.local].model` 一致。

**Q：8–10 GB 顯卡同時執行 `llama-server` 與 `faster-whisper` 時 VRAM 不足怎麼辦？**
啟動 `llama-server` 時加上 `-np 1 -ctk q8_0 -ctv q8_0 -fa on`（限制為單一 KV 快取插槽，可節省 1 GB 以上 VRAM），使用 Q5/Q6 7B–8B 模型，或改裝 `[whisper]` 讓語音辨識以 CPU（`int8`）執行，把 VRAM 留給 LLM。

**Q：本機模型拒絕翻譯成人／親密對白（`ERR_LLM_REFUSAL`）？**
請改用無審查／去除拒絕限制（abliterated）的本機模型（`Huihui-Qwen3-8B-abliterated-v2`、`Qwen3.5-9B-Uncensored-HauhauCS-Aggressive`，或僅需 `zh-Hans`/`en` 時的 `Huihui-HY-MT1.5-7B-abliterated`）並加上 `--nsfw`。

**Q：修改人名術語表或切換語言時，如何避免重新執行耗時的語音辨識？**
使用 `kotosub retranslate` 直接重複利用 `.kotosub_cache/` 內的辨識快取：
```bash
kotosub retranslate movie.mkv -b updated_names.yaml -t zh-HK --no-resume
```

**Q：可以透過 GUI 或批次腳本呼叫 `kotosub` 嗎？**
可以。給人閱讀的紀錄與表格一律輸出到 `stderr`；除非明確加上 `--json-events`（結構化 NDJSON 進度事件）或在 `kotosub models` 加上 `--json`，否則 `stdout` 會保持空白。

---

## 結束代碼

| 代碼 | 說明 |
| ---: | :--- |
| `0` | 成功——已輸出字幕與 `*.report.json`，0 筆品管標記。 |
| `2` | 完成但含品管標記——字幕已正常寫入，請查閱 `*.report.json`。 |
| `10` | 設定檔、命令列參數或術語表格式錯誤。 |
| `15` | 執行前預檢未通過（已中止並寫出預檢報告）。 |
| `20` | 媒體檔案、FFmpeg、字幕解析或人聲分離錯誤。 |
| `30` | 語音辨識（ASR）失敗，或 `retranslate` 找不到辨識快取。 |
| `40` | LLM 伺服器無法連線、驗證失敗或請求發生錯誤。 |
| `1` | 未預期的內部錯誤或使用者中斷。 |

---

## 更新與移除

### 更新

```bash
uv tool install --force --reinstall --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"
```

### 完整移除

1. 移除命令列工具：
   ```bash
   uv tool uninstall kotosub
   # 若曾安裝分離器：
   uv tool uninstall demucs
   uv tool uninstall audio-separator
   ```
2. 刪除工作資料夾中產生的 `.kotosub_cache/`、`kotosub.toml`、`binding.yaml` 與 `*.report.json` / `*.smoketest.report.*`。
3. 刪除全域設定資料夾（如有）：
   - **Windows：** `%LOCALAPPDATA%\kotosub`（與 `%APPDATA%\kotosub`）
   - **macOS：** `~/Library/Application Support/kotosub`
   - **Linux：** `~/.config/kotosub`
4. 選用——清理模型快取 `~/.cache/huggingface`（Windows 為 `%USERPROFILE%\.cache\huggingface`）、本機 `.gguf` 檔案或執行 `uv cache clean`。

---

## 開發與測試

```bash
git clone https://github.com/SkogkattL/kotosub.git
cd kotosub
uv sync --dev
uv run pytest -v
uv run mypy --strict src tests
uv run ruff check src tests
```

---

## 支持專案

如果 `kotosub` 幫到了你，歡迎在 [Ko-fi](https://ko-fi.com/skogkatt) 請我喝杯咖啡。

---

## 授權條款

**MIT**（[LICENSE](LICENSE)）——個人與商業用途皆免費。`kotosub` 本身不含任何 AI 模型權重，使用前請另行確認所選本機 ASR/LLM 模型的授權條款。
