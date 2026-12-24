# kotosub

[![Python 3.11-3.14](https://img.shields.io/badge/python-3.11--3.14-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Formats: ASS | SRT | LRC | VTT](https://img.shields.io/badge/formats-ASS%20%7C%20SRT%20%7C%20LRC%20%7C%20VTT-orange)](#主な機能)
[![Local-First](https://img.shields.io/badge/privacy-local--first-purple)](#クイックスタート--nsfw-モード--nsfw--video--asmr)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/skogkatt)

[English](README.md) | [简体中文](README.zh-Hans.md) | [繁體中文](README.zh-Hant.md) | **日本語**

**動画・映画・音声・ASMR 向けのローカル日本語字幕生成 CLI ツール。**

`kotosub` は日本語の動画・音声（`.mkv`、`.mp4`、`.wav`、`.flac`、`.mp3`）または既存の `.srt`/`.ass` 字幕を、完全ローカル環境で品質検証済みの `.ass`、`.srt`、`.lrc`、`.vtt` 字幕へ変換します。

### 主な機能

- **動画・映画・複数トラック ASMR フォルダに対応：** 単一ファイルから音声アルバム全体のバッチ処理まで対応。動画モードは `.ass` / `.srt`（動画解像度を自動検出）を出力し、ASMR モードは `.lrc` / `.vtt` を出力（ささやき声に配慮した音声フィルターおよびステレオ / バイノーラル音声のチャンネル処理 `mono_mix` / `left` / `right` / `dual_merge` に対応）。
- **完全ローカル NSFW モード（`--nsfw`）：** `--mode video`・`--mode asmr` の両方と併用可能。クラウド API への送信を強制ロックし、実行前にローカル LLM の拒否チェックを行い、吐息・喘ぎ声のループ誤認識を整理（`--vocalization-policy`）した上で、文字起こしキャッシュ保存後に一時 WAV を自動削除します。
- **多言語翻訳 & バイリンガル字幕：** 簡体字中国語（`zh-Hans` / `cn`）、繁体字中国語（`zh-Hant` / `tw`）、香港繁体字（`zh-HK` / `hk`）、英語（`en`）、日本語書き起こしのみ（`ja` / `jp`）に対応。バイリンガル表示や日本語字幕の個別出力（`--source-track [off|bilingual|separate]`）も選べます。
- **カスタム用語集・キャラクター名指定（`-b`）：** 複数の YAML/TOML 用語集を重ねて適用でき、ASR の誤変換補正やキャラクター名・専門用語の表記統一が可能です。
- **高速な再翻訳 & レジューム：** 文字起こし結果を `.kotosub_cache/` に保存するため、固有名詞の修正や翻訳先言語の変更は `kotosub retranslate` で音声認識をやり直さずに即座に完了。中断された翻訳もチェックポイントから再開できます。
- **実行前チェック & 自動品質レポート：** 長時間処理の前に環境・接続・モデル応答をチェックし、翻訳後は翻訳漏れ・日本語仮名の残留・簡体字/繁体字の混在・表示速度（読み上げ速度）超過・用語漏れ・AI による拒否を自動検査して `*.report.json` を出力します。
- **軽量な純 Python コア：** 本体依存は純 Python（`3.11–3.14`）のみ。音声認識（`faster-whisper` / CUDA）やボーカル分離（`demucs` / `audio-separator`）はオプションとして必要に応じて追加でき、翻訳は OpenAI 互換ローカルサーバー（`llama-server`、Ollama、LM Studio、vLLM）に接続します。

---

## モデルの選び方

| 用途 | おすすめ音声認識（ASR） | おすすめローカル翻訳 LLM | 推奨オプション・補足 |
| :--- | :--- | :--- | :--- |
| **動画・アニメ・映画・長時間ファイル（30–120分以上）** | `large-v3-turbo`（`faster-whisper`） | `Qwen3-8B`（8 GB GPU）または `Qwen3-14B`（12–16 GB GPU） | `--mode video --separator none`（NVIDIA GPU なら `[whisper-cuda]` で約15〜20倍高速。BGM が非常に大きい場合のみ `2pass` 分離を使用） |
| **通常 ASMR・小声の朗読** | `anime-whisper`（または `large-v3-turbo`） | `Qwen3-8B` または `Qwen3-14B` | `--mode asmr`（ささやき声を消さないよう `separator = "none"` を維持） |
| **NSFW ASMR・親密なささやき音声** | `anime-whisper` | `Huihui-Qwen3-8B-abliterated-v2` *（全言語対応）* または `Huihui-HY-MT1.5-7B-abliterated` *（`zh-Hans` / `en`、`llama-server` 向け）* | `--mode asmr --nsfw`（`large-v3-turbo` が落としやすい小声・吐息混じりのセリフも `anime-whisper` なら拾えます） |
| **NSFW 動画** | `anime-whisper` *（小声多め）* または `large-v3-turbo` *（通常会話）* | `Huihui-Qwen3-8B-abliterated-v2`（8–10 GB）または `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive`（10–12 GB） | `--mode video --nsfw`（ローカル限定ロック・デフォルトで分離無効 `separator = "none"`） |
| **CPU のみ / 省 VRAM（4–6 GB）** | `large-v3-turbo` *（CPU `int8`）* | `Qwen3-4B` *（全言語）* または `HY-MT1.5-1.8B` *（`zh-Hans` / `en`、`llama-server` 向け）* | `--preset lite-cpu`（`separator = "none"`） |
| **高品質（16–24 GB GPU / 32 GB+ Mac）** | `large-v3-turbo` *（動画）* または `anime-whisper` *（ASMR）* | `Qwen3-14B`、`Qwen3-30B-A3B`、`Qwen3-32B`、`Gemma-4-26B-A4B` | `--preset quality-16gb` または `--preset max-24gb` |

> **`TranslateGemma` と `Sakura` を推奨一覧から外している理由：**
> `TranslateGemma` はチャットテンプレートがシステムプロンプトや構造化 JSON バッチを受け付けず、`Sakura` 系ファインチューンモデルは厳格な JSON 字幕バッチではなく固定のプレーンテキスト形式のプロンプト向けに学習されているためです。安定した結果を得るには、上表のおすすめモデル（または下部の[モデル一覧](#モデル一覧)にある検証済みモデル）をご利用ください。

---

## 動作要件

- **OS：** Windows 10/11、macOS（Apple Silicon / Intel）、Linux
- **Python：** `3.11–3.14`（`>=3.11,<3.15`、`uv` が自動管理）
- **パッケージ管理ツール：** [`uv`](https://docs.astral.sh/uv/)
- **FFmpeg（`ffmpeg` + `ffprobe`）：** 動画・音声の入力に必須（`.srt`/`.ass` のみの翻訳では不要）
- **Windows Visual C++ 再頒布可能パッケージ（x64）：** 新規 Windows で `faster-whisper`（`ctranslate2.dll`）を使う場合に必須
- **ローカル LLM サーバー：** OpenAI 互換サーバー（[`llama-server`](https://github.com/ggml-org/llama.cpp) 推奨。[Ollama](https://ollama.com/)、[LM Studio](https://lmstudio.ai/)、vLLM も利用可。`-t ja` 使用時は不要）
- **ディスク容量：** 本体数 MB ＋ 使用する音声認識・LLM モデル用に **5〜25 GB** 程度。

---

## インストール

### 1. 事前準備

1. **`uv` をインストール：**

   ```powershell
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **`ffmpeg`（`ffprobe` 含む）をインストール：**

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

3. **Windows のみ（`faster-whisper` 利用時）：** **Microsoft Visual C++ Redistributable (x64)** をインストール：

   ```powershell
   winget install Microsoft.VCRedist.2015+.x64
   ```

   *（または [aka.ms/vs/17/release/vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe) から直接入手。）*

4. **ローカル LLM サーバーを準備：**
   - **推奨：** [`llama.cpp`](https://github.com/ggml-org/llama.cpp)（`llama-server`）— 厳格な `json_schema` 文法制約、KV キャッシュ量子化、Flash Attention、`enable_thinking = false` に対応。
   - **その他：** [Ollama](https://ollama.com/)（`http://127.0.0.1:11434/v1`）、[LM Studio](https://lmstudio.ai/)（`http://127.0.0.1:1234/v1`）、vLLM。

5. **任意 — ボーカル分離ツール（BGM が大きい動画向け）：**

   ```bash
   # 汎用（8 GB GPU / Mac）
   uv tool install demucs

   # 高精度（12-24 GB GPU / Apple Silicon）
   uv tool install "audio-separator[gpu]"
   ```

   *（ASMR・静かな会話・`--separator none` 運用では不要です。）*

### 2. `kotosub` をインストール

環境に合わせて選択してください。Python 3.15 が自動取得されて `onnxruntime` のビルドエラーになるのを防ぐため、`--python "<3.15"` を付けて実行します：

```bash
# Windows / Linux NVIDIA GPU（推奨：CUDA 12 + cuDNN 9 を同梱、CUDA Toolkit 本体不要）
uv tool install --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"

# macOS / CPU / 既存 CUDA 環境（CUDA DLL 未導入時は自動的に CPU int8 へフォールバック）
uv tool install --python "<3.15" "kotosub[whisper] @ git+https://github.com/SkogkattL/kotosub.git"

# 純 Python コアのみ（既存 .srt/.ass の翻訳や外部 HTTP ASR サーバー向け）
uv tool install --python "<3.15" "git+https://github.com/SkogkattL/kotosub.git"
```

動作確認：

```bash
kotosub --version
kotosub --help
```

---

## クイックスタート — 動画・通常 ASMR

### 1. 設定ファイルと用語集テンプレートを生成

```bash
# 動画・アニメ・映画（8-10 GB GPU または 16 GB Mac）
kotosub init --preset balanced-8gb -t en

# ASMR / 音声アルバム（.lrc + .vtt 出力、ボーカル分離オフ）
kotosub init --mode asmr --preset balanced-8gb -t zh-Hans
```

プリセット一覧：`lite-cpu`、`balanced-8gb`、`quality-16gb`、`max-24gb`。すべて標準でローカル `faster-whisper`（`large-v3-turbo`）と、思考モードを無効化した Qwen3 が設定されます。

> **ASMR のコツ：** `kotosub.toml` の `[asr]` で `model = "anime-whisper"` に変更すると、ささやき声や吐息混じりの日本語認識精度が大きく向上します（`"anime-whisper"` は `kotosub` が自動でモデル ID に解決します）。

### 2. ローカル LLM サーバーを起動

`--alias` が `kotosub.toml` の `[llm.local].model` と一致するように起動します。8–10 GB GPU では `-np 1 -ctk q8_0 -ctv q8_0 -fa on` を付けると VRAM を節約して `faster-whisper` と共存できます：

```bash
llama-server \
  -m /path/to/Qwen3-8B-Q5_K_M.gguf \
  --alias Qwen3-8B \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 4096 \
  -np 1 -ngl 99 -fa on \
  -ctk q8_0 -ctv q8_0
```

> **Qwen3 / Qwen3.5・Gemma 4：** 思考トークンによる速度低下や出力への混入を防ぐため、`[llm.local.extra_body]` の `chat_template_kwargs = { enable_thinking = false }`（`kotosub init` で自動記述）を維持してください（古い `llama-server` では `--jinja` も併用）。

### 3. 環境チェック

```bash
# ffmpeg・ボーカル分離・ASR・LLM サーバー・モデル設定をまとめて診断
kotosub doctor

# クイック事前チェック（実ファイルを渡して音声込みで検証することも可能）
kotosub smoketest --mode fast -b binding.yaml
```

### 4. 字幕を生成

```bash
# 動画・映画（ボーカル分離ツール未導入の場合は --separator none）
kotosub run movie.mkv --separator none -b binding.yaml -t en

# バイリンガル字幕（翻訳 + 日本語）＋ OP/ED 歌詞区間指定
kotosub run episode04.mkv \
  --separator none \
  -b series.yaml -b ep04.yaml \
  -t en \
  --source-track bilingual \
  --lyrics-range 01:30-03:00 \
  --lyrics-range 22:10-23:40

# ASMR アルバムフォルダ一括処理 -> 各トラックの .lrc / .vtt / レポートを出力
kotosub run ./voice_album --mode asmr -b character.yaml -t zh-Hans

# 保存済み文字起こしから即座に再翻訳（用語集更新や別言語出力、ASR 再実行なし）
kotosub retranslate movie.mkv -b fixed_names.yaml -t zh-Hant -f srt

# 既存の日本語字幕ファイルを直接翻訳（FFmpeg・ASR をスキップ）
kotosub run episode04.ja.srt -b series.yaml -t en -f ass

# 日本語文字起こしのみ（LLM サーバー不要）
kotosub run episode04.mkv --separator none -t ja
```

---

## クイックスタート — NSFW モード（`--nsfw` + `video` / `asmr`）

`--nsfw`（または `kotosub.toml` の `nsfw = true`）を有効にすると、以下が自動適用されます：
- **完全ローカル強制ロック：** クラウド API へのフォールバックを強制無効化し、プライベートな音声やテキストが PC 外へ送信されないようにします。
- **事前拒否チェック：** 実行前にテスト用の親密な日本語セリフで、ローカルモデルが拒否・検閲しないことを確認します。
- **吐息・喘ぎ声のループ整理：** 反復的な呼吸・喘ぎ声の誤認識をデフォルトで簡潔化（`--vocalization-policy [drop|compact|keep]`）。後から `kotosub retranslate` で文字起こしをやり直さずに再調整できます。
- **一時 WAV 自動削除：** `.asr.json` 保存直後に一時 WAV を削除し、`--mode video --nsfw` でも小声を守るためデフォルトで `separator = "none"` に設定。

### セットアップ手順

1. **NSFW 設定を作成：**

   ```bash
   # 8-10 GB GPU（Huihui-Qwen3-8B-abliterated-v2 を自動選択）
   kotosub init --mode asmr --nsfw --preset balanced-8gb -t zh-Hans

   # 10-24 GB GPU（Qwen3.5-9B-Uncensored-HauhauCS-Aggressive を自動選択。zh-HK は Huihui-Qwen3-8B-abliterated-v2）
   kotosub init --mode asmr --nsfw --preset quality-16gb -t en
   ```

   ASMR / 小声の NSFW 音声では、`kotosub.toml` の `[asr].model` を `"anime-whisper"` に設定してください。

2. **無検閲 / 拒否解除（abliterated）ローカルモデルを起動：**

   ```bash
   llama-server \
     -m /path/to/Huihui-Qwen3-8B-abliterated-v2-Q6_K.gguf \
     --alias Huihui-Qwen3-8B-abliterated-v2 \
     --host 127.0.0.1 --port 8080 \
     --ctx-size 4096 \
     -np 1 -ngl 99 -fa on \
     -ctk q8_0 -ctv q8_0
   ```

   *（`zh-Hans` または `en` 限定なら軽量な `Huihui-HY-MT1.5-7B-abliterated` も利用できます。`-m`・`--alias` を指定し、`kotosub.toml` の `[llm.local].model` を更新すると、`llama-server` 上で厳格な JSON スキーマ文法制約が自動適用されます。）*

3. **拒否チェック後に実行：**

   ```bash
   kotosub doctor --mode asmr --nsfw
   kotosub smoketest ./asmr_album --profile asmr --nsfw --mode full

   # NSFW ASMR フォルダ一括
   kotosub run ./asmr_album --mode asmr --nsfw -t zh-Hans

   # NSFW 動画
   kotosub run clip01.mp4 --mode video --nsfw -t en

   # 吐息ポリシーを変えて即座に再翻訳
   kotosub retranslate ./asmr_album/01.wav --mode asmr --nsfw --vocalization-policy drop
   ```

---

## モデル一覧

CLI から VRAM・言語・用途別に検索できます：

```bash
kotosub models --vram 8
kotosub models --domain nsfw
kotosub models --stage asr
kotosub models --stage llm -t zh-HK --json
```

### ハードウェアプリセット（`kotosub init --preset <name>`）

| プリセット | 想定環境 | デフォルト ASR | 通常 LLM（`batch_size`） | `--nsfw` LLM |
| :--- | :--- | :--- | :--- | :--- |
| `lite-cpu` | CPU のみ / 8 GB RAM | `faster-whisper`（`large-v3-turbo`） | `Qwen3-4B`（`12`） | `Huihui-Qwen3-8B-abliterated-v2` |
| `balanced-8gb` | 8–10 GB GPU / 16 GB Mac | `faster-whisper`（`large-v3-turbo`） | `Qwen3-8B`（`16`） | `Huihui-Qwen3-8B-abliterated-v2` |
| `quality-16gb` | 12–16 GB GPU / 32 GB Mac | `faster-whisper`（`large-v3-turbo`） | `Qwen3-14B`（`25`） | `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` |
| `max-24gb` | 24 GB GPU / 36 GB+ Mac | `faster-whisper`（`large-v3-turbo`） | `Qwen3-30B-A3B`（`30`） | `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` |

### 通常翻訳 LLM

| モデル ID | 推定 VRAM | おすすめ用途 | 対応言語 | バッチ（推奨 / 最大） | 備考 |
| :--- | ---: | :--- | :--- | :---: | :--- |
| `Qwen3-4B` | 3.0 GB | CPU / 4–6 GB GPU / 8 GB Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 12 / 20 | 軽量 Apache 2.0 モデル。`enable_thinking = false` を設定。 |
| `Qwen3-8B` | 4.6 GB | **8 GB GPU / 映画・長時間動画** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 16 / 30 | 8 GB 環境の定番。全ターゲットで安定。思考モード無効推奨。 |
| `Qwen3-14B` | 8.3 GB | **12–16 GB GPU / 長編動画** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 25 / 35 | 大バッチや厳格な用語集に最適。思考モード無効推奨。 |
| `Qwen3-30B-A3B` | 18.0 GB | 24 GB GPU / 36 GB+ Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 30 / 40 | 高速 MoE、自然な対話品質。思考モード無効推奨。 |
| `Qwen3-32B` | 19.0 GB | 24 GB GPU / 36 GB+ Mac | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 30 / 40 | Dense（非 MoE）モデルとしてローカル最高水準の翻訳品質。思考モード無効推奨。 |
| `Gemma-4-26B-A4B` | 18.0 GB | 24 GB GPU / 32–36 GB Mac | `en`, `zh-Hant`, `zh-HK`, `zh-Hans` | 30 / 40 | 高速 MoE（アクティブ約 3.8B パラメータ）、英語・繁体字に強い。思考無効＋`llama-server --jinja` 推奨。 |
| `HY-MT1.5-1.8B` | 2.0 GB | 超軽量 CPU / 4 GB GPU | `zh-Hans`, `en` | 12 / 20 | 翻訳特化モデル。`llama-server`/vLLM の `json_schema` 必須（繁体字は Qwen3 推奨）。 |
| `HY-MT1.5-7B` | 5.0 GB | 8 GB GPU（`zh-Hans` / `en` 向け） | `zh-Hans`, `en` | 16 / 25 | 高速翻訳モデル。`json_schema` 必須（繁体字は Qwen3 推奨）。 |

### NSFW / 無検閲翻訳 LLM

| モデル ID | 推定 VRAM / 量子化 | おすすめ用途 | 対応言語 | バッチ（推奨 / 最大） | 備考 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `Huihui-Qwen3-8B-abliterated-v2` | 7.0 GB *（Q5_K_M / Q6_K）* | **8–10 GB GPU NSFW 万能モデル** | `zh-Hans`, `zh-Hant`, `zh-HK`, `en` | 16 / 30 | 厳格 JSON に最も強く全言語対応。思考モード無効推奨。 |
| `Huihui-HY-MT1.5-7B-abliterated` | 6.0 GB *（Q5_K_M / Q6_K）* | **省メモリ NSFW ASMR（`zh-Hans` / `en`）** | `zh-Hans`, `en` | 16 / 25 | 高速・拒否なし。`llama-server`/vLLM の `json_schema` 必須（繁体字は `Huihui-Qwen3` 推奨）。 |
| `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` | 7.5 GB *（Q4_K_M / Q5_K_M）* | **10–16 GB GPU 高性能 NSFW** | `zh-Hans`, `zh-Hant`, `en` | 16 / 30 | 文脈理解と日英・日中翻訳の品質が高く、拒否なし。思考モード無効推奨。 |

### 音声認識（ASR）モデル

| モデル ID | バックエンド | 推定 VRAM | おすすめ用途 | 備考 |
| :--- | :--- | ---: | :--- | :--- |
| `faster-whisper-large-v3-turbo` | `faster-whisper` | 3.0 GB | **動画・映画・アニメ・長時間ファイル** | 高速＆単語レベルタイムスタンプ対応（`large-v3-turbo`）。RTX 3080 + `[whisper-cuda]` で80分映画を約2分で文字起こし。 |
| `anime-whisper` | `faster-whisper` | 2.5 GB | **ASMR・NSFW・ささやき音声** | `quantumcookie/anime-whisper-ct2` に自動解決。`large-v3-turbo` が落としやすい小声・親密なセリフも拾い、Silero VAD で自動区間分割。 |
| `kotoba-whisper-v2` | `faster-whisper` | 2.5 GB | 高速な日本語会話 | `kotoba-tech/kotoba-whisper-v2.0-faster` に自動解決（Silero VAD 自動分割）。 |
| `Qwen3-ASR-0.6B` / `1.7B` *（上級者向け）* | `qwen3-asr-http` | 2.0–5.0 GB | Linux HTTP ASR サーバー | 標準の `vllm serve` は単語タイムスタンプを返さないため、`Qwen3-ForcedAligner-0.6B` ラッパーと `--served-model-name` が必要。 |

---

## トラブルシューティング & Q&A

**Q：Windows でインストール時に Python 3.15 / `onnxruntime` の wheel が見つからずエラーが出る。**
`uv tool install` に `--python "<3.15"`（または `--python 3.13`）を付けて実行してください。Python 未導入の新しい Windows 環境では、`uv` が `kotosub` のバージョン制約を読む前に Python 3.15 を自動取得してしまうことがあります。

**Q：Windows で `ctranslate2.dll` / `DLL load failed` エラーが出る。**
Microsoft Visual C++ 再頒布可能パッケージ（x64）をインストールしてください：
```powershell
winget install Microsoft.VCRedist.2015+.x64
```

**Q：NVIDIA GPU があるのに `cublas64_12.dll not found; falling back to CPU (int8)` と表示される。**
通常の `kotosub[whisper]` には CUDA DLL が含まれないため安全に CPU へフォールバックします。CUDA Toolkit 本体を入れずに GPU 実行するには `[whisper-cuda]` をインストールしてください：
```bash
uv tool install --force --reinstall --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"
```

**Q：`exit code 2 (FLAGGED)` で終了した。失敗したの？**
いいえ、字幕ファイルはすべて正常に出力されています。終了コード `2` は「小声による低信頼度、表示速度の超過、日本語仮名の残留などの注意フラグが 1 件以上あった」という通知です。字幕と同じ場所の `*.report.json` で該当行とタイムスタンプを確認できます。

**Q：ASMR / NSFW 音声で `large-v3-turbo` が小声のセリフを飛ばしてしまう。**
標準の Whisper モデルは非常に小さな声や吐息混じりの親密なセリフを省いてしまうことがあります。`kotosub.toml` の `[asr].model` を `"anime-whisper"` に変更し、`--mode asmr` かつ `separator = "none"` で実行してください。

**Q：`anime-whisper` や `kotoba-whisper-v2` で `WARN_ASR_NO_WORD_TIMESTAMPS` が出る。**
これらの蒸留モデルは単語レベルのタイムスタンプ位置合わせ機能を持たないため、`kotosub` が自動的に Silero VAD で発話単位のタイムスタンプを付与します。動作に問題はなく、`[asr]` で `word_timestamps = false` にすれば警告を消せます。

**Q：動画処理で `ERR_SEPARATOR_NOT_FOUND` が出る。**
`balanced-8gb` などの動画プリセットは既定で `separator = "2pass"` です。`--separator none` を付けて実行するか（多くのアニメ・映画は `large-v3-turbo` だけで十分高精度）、`uv tool install demucs` を実行してください。

**Q：`Qwen3` や `Gemma-4` が極端に遅い、または `ERR_LLM_THINK_LEAK` が出る。**
`kotosub.toml` で思考モードを無効にしてください：
```toml
[llm.local.extra_body]
chat_template_kwargs = { enable_thinking = false }
```
古い `llama-server` では起動時に `--jinja` も指定してください。

**Q：`kotosub doctor` で `model '...' not listed in /v1/models` や `ERR_LLM_UNREACHABLE` が出る。**
ローカル LLM サーバーが `[llm.local].base_url`（既定 `http://127.0.0.1:8080/v1`）で起動しているか、また `--alias`（Ollama の場合はモデル名）が `kotosub.toml` の `[llm.local].model` と一致しているか確認してください。

**Q：8–10 GB GPU で `llama-server` と `faster-whisper` を同時実行すると VRAM 不足になる。**
`llama-server` に `-np 1 -ctk q8_0 -ctv q8_0 -fa on` を指定して KV スロットを 1 つに絞る（1 GB 以上節約可能）、Q5/Q6 の 7B–8B モデルを使う、または音声認識を CPU 版 `[whisper]`（CPU `int8`）に切り替えて VRAM を LLM に譲ってください。

**Q：ローカル LLM が成人向けセリフを拒否する（`ERR_LLM_REFUSAL`）。**
無検閲 / 拒否解除（abliterated）ローカルモデル（`Huihui-Qwen3-8B-abliterated-v2`、`Qwen3.5-9B-Uncensored-HauhauCS-Aggressive`、`zh-Hans`/`en` 向けなら `Huihui-HY-MT1.5-7B-abliterated`）へ切り替え、`--nsfw` を指定してください。

**Q：文字起こしをやり直さずに固有名詞だけ直したり別言語へ翻訳したい。**
`.kotosub_cache/` のキャッシュを再利用する `kotosub retranslate` を使ってください：
```bash
kotosub retranslate movie.mkv -b updated_names.yaml -t en --no-resume
```

**Q：GUI やバッチツールから `kotosub` をスクリプト制御できますか？**
はい。人間向けのログや表は常に `stderr` へ出力され、`--json-events`（構造化 NDJSON の進捗イベント）または `kotosub models --json` を指定しない限り `stdout` は空のまま保たれます。

---

## 終了コード

| コード | 意味 |
| ---: | :--- |
| `0` | 正常終了（フラグ 0 件で字幕・レポート出力完了）。 |
| `2` | フラグ付き完了（字幕は正常出力。詳細は `*.report.json` を確認）。 |
| `10` | 設定・CLI 引数・用語集スキーマのエラー。 |
| `15` | 事前スモークテスト失敗（本処理前に中断、レポート出力済み）。 |
| `20` | メディア読み込み・FFmpeg・字幕パース・ボーカル分離のエラー。 |
| `30` | 音声認識（ASR）失敗、または `retranslate` 時のキャッシュ不在。 |
| `40` | LLM サーバー接続不可・認証エラー・API リクエスト失敗。 |
| `1` | 予期しない内部エラーまたはユーザー中断。 |

---

## アップデートとアンインストール

### アップデート

```bash
uv tool install --force --reinstall --python "<3.15" "kotosub[whisper-cuda] @ git+https://github.com/SkogkattL/kotosub.git"
```

### アンインストール

1. CLI ツールを削除：
   ```bash
   uv tool uninstall kotosub
   # 分離ツールを入れた場合：
   uv tool uninstall demucs
   uv tool uninstall audio-separator
   ```
2. 作業フォルダ内の `.kotosub_cache/`、`kotosub.toml`、`binding.yaml`、`*.report.json`、`*.smoketest.report.*` を削除。
3. グローバル設定ディレクトリ（存在する場合）を削除：
   - **Windows：** `%LOCALAPPDATA%\kotosub`（および `%APPDATA%\kotosub`）
   - **macOS：** `~/Library/Application Support/kotosub`
   - **Linux：** `~/.config/kotosub`
4. 任意 — モデルキャッシュ `~/.cache/huggingface`（Windows は `%USERPROFILE%\.cache\huggingface`）、手元の `.gguf` ファイル削除、または `uv cache clean`。

---

## 開発・テスト

```bash
git clone https://github.com/SkogkattL/kotosub.git
cd kotosub
uv sync --dev
uv run pytest -v
uv run mypy --strict src tests
uv run ruff check src tests
```

---

## サポート

`kotosub` が役に立ったら、[Ko-fi](https://ko-fi.com/skogkatt) からコーヒー 1 杯応援してもらえると嬉しいです。

---

## ライセンス

**MIT**（[LICENSE](LICENSE)）— 個人・商用問わず無料で利用できます。`kotosub` 自体は AI モデルの重みを同梱していないため、ご利用になる各ローカル ASR/LLM モデルのライセンスもあわせてご確認ください。
