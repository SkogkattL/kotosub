"""Recommended local model catalog, hardware presets, and configuration quirk checks."""

from __future__ import annotations

import ipaddress
import tomllib
from functools import lru_cache
from importlib import resources
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field

from kotosub.config import KotosubConfig
from kotosub.languages import TargetLang, resolve_language
from kotosub.models import ConfigError, FrozenModel, OperatingMode, SeparatorMode

CatalogStage = Literal["llm", "asr", "separator"]
CatalogDomain = Literal["general", "anime", "lyrics", "asmr", "nsfw"]
PresetName = Literal["lite-cpu", "balanced-8gb", "quality-16gb", "max-24gb"]

VALID_STAGES: tuple[str, ...] = ("llm", "asr", "separator", "all")
VALID_DOMAINS: tuple[str, ...] = ("general", "anime", "lyrics", "asmr", "nsfw")
VALID_PRESETS: tuple[PresetName, ...] = (
    "lite-cpu",
    "balanced-8gb",
    "quality-16gb",
    "max-24gb",
)


class CatalogModel(FrozenModel):
    """Single recommended model entry loaded from `data/models.toml`."""

    id: str = Field(min_length=1)
    stage: CatalogStage
    vram_gb: float = Field(ge=0.0)
    cpu_friendly: bool = False
    best_fit: str
    targets: tuple[TargetLang, ...]
    domains: tuple[CatalogDomain, ...]
    backend: str | None = None
    recommended_batch_size: int | None = Field(default=None, gt=0)
    max_batch_size: int | None = Field(default=None, gt=0)
    quirks: tuple[str, ...] = ()
    nsfw_safe: bool = False
    notes: str = ""


class HardwarePreset(FrozenModel):
    """Hardware-tier preset used by `kotosub init --preset <name>`."""

    name: PresetName
    target_machine: str
    separator: SeparatorMode
    separator_note: str
    asr_backend: Literal["faster-whisper", "openai-http", "qwen3-asr-http"]
    asr_model: str
    llm_model: str
    llm_batch_size: int = Field(gt=0)
    disable_qwen3_thinking: bool = False


class ModelCatalog(FrozenModel):
    """Validated bundle of catalog models and hardware presets."""

    models: tuple[CatalogModel, ...]
    presets: dict[str, HardwarePreset]


class CatalogQuirkWarning(FrozenModel):
    """Guardrail warning emitted when `KotosubConfig` hits a known model/mode quirk."""

    code: str
    model: str
    message: str
    suggestion: str


@lru_cache(maxsize=1)
def load_catalog() -> ModelCatalog:
    """Load and validate the bundled `models.toml` catalog."""
    data_text = (
        resources.files("kotosub.data")
        .joinpath("models.toml")
        .read_text(encoding="utf-8")
    )
    raw = tomllib.loads(data_text)
    return ModelCatalog.model_validate(raw)


def filter_models(
    *,
    stage: str = "all",
    target: str | TargetLang | None = None,
    vram_gb: float | None = None,
    domain: str | None = None,
    catalog: ModelCatalog | None = None,
) -> tuple[CatalogModel, ...]:
    """Filter catalog models by stage, target language, max VRAM budget, and domain."""
    normalized_stage = stage.strip().lower()
    if normalized_stage not in VALID_STAGES:
        raise ConfigError(
            f"Unsupported stage {stage!r}. Valid values: {', '.join(VALID_STAGES)}."
        )

    resolved_target: TargetLang | None = None
    if target is not None:
        try:
            resolved_target = resolve_language(target)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc

    normalized_domain: str | None = None
    if domain is not None:
        normalized_domain = domain.strip().lower()
        if normalized_domain not in VALID_DOMAINS:
            raise ConfigError(
                f"Unsupported domain {domain!r}. Valid values: {', '.join(VALID_DOMAINS)}."
            )

    if vram_gb is not None and vram_gb < 0:
        raise ConfigError(f"VRAM filter must be >= 0, got {vram_gb}.")

    cat = catalog if catalog is not None else load_catalog()
    results: list[CatalogModel] = []
    for entry in cat.models:
        if normalized_stage != "all" and entry.stage != normalized_stage:
            continue
        if resolved_target is not None and resolved_target not in entry.targets:
            continue
        if vram_gb is not None:
            if vram_gb == 0:
                if not entry.cpu_friendly:
                    continue
            elif entry.vram_gb > vram_gb:
                continue
        if normalized_domain is not None and normalized_domain not in entry.domains:
            continue
        results.append(entry)

    return tuple(results)


def get_preset(name: str, *, catalog: ModelCatalog | None = None) -> HardwarePreset:
    """Return a hardware preset by name or raise `ConfigError`."""
    cat = catalog if catalog is not None else load_catalog()
    key = name.strip().lower()
    preset = cat.presets.get(key)
    if preset is None:
        valid = ", ".join(VALID_PRESETS)
        raise ConfigError(f"Unknown preset {name!r}. Valid presets: {valid}.")
    return preset


def find_catalog_model(
    model_name: str,
    *,
    stage: CatalogStage | None = None,
    catalog: ModelCatalog | None = None,
) -> CatalogModel | None:
    """Best-effort case-insensitive match of a configured model name against the catalog.

    Prefers exact ID matches first, then the most specific (longest) catalog ID
    contained in `model_name` so abliterated/specialized variants (e.g.
    `Huihui-HY-MT1.5-7B-abliterated`) are never shadowed by base model entries.
    """
    cat = catalog if catalog is not None else load_catalog()
    needle = model_name.strip().lower()
    if not needle:
        return None

    candidates = [
        entry for entry in cat.models if stage is None or entry.stage == stage
    ]
    for entry in candidates:
        if needle == entry.id.lower():
            return entry

    contained = [entry for entry in candidates if entry.id.lower() in needle]
    if contained:
        return max(contained, key=lambda e: len(e.id))

    reverse_contained = [entry for entry in candidates if needle in entry.id.lower()]
    if reverse_contained:
        return min(reverse_contained, key=lambda e: len(e.id))

    return None


def is_localhost_url(url: str) -> bool:
    """Return True iff `url` targets a loopback/localhost host."""
    raw = url.strip()
    if not raw:
        return False
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost") or host == "0.0.0.0":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_model_nsfw_safe(
    model_name: str,
    *,
    stage: CatalogStage = "llm",
    catalog: ModelCatalog | None = None,
) -> bool:
    """Return True if `model_name` matches an `nsfw`-tagged / `nsfw_safe` catalog model."""
    entry = find_catalog_model(model_name, stage=stage, catalog=catalog)
    if entry is None:
        return False
    return entry.nsfw_safe or ("nsfw" in entry.domains)


def select_nsfw_llm_for_preset(
    preset: HardwarePreset,
    target_lang: TargetLang,
    *,
    catalog: ModelCatalog | None = None,
) -> tuple[str, int, bool]:
    """Select an `nsfw`-tagged local LLM matching `preset` and `target_lang`.

    Returns `(model_id, batch_size, disable_qwen3_thinking)`.
    """
    cat = catalog if catalog is not None else load_catalog()

    preferred_ids: tuple[str, ...]
    if preset.name in ("lite-cpu", "balanced-8gb"):
        if target_lang == TargetLang.ZH_HK:
            preferred_ids = ("Huihui-Qwen3-8B-abliterated-v2",)
        else:
            preferred_ids = (
                "Huihui-Qwen3-8B-abliterated-v2",
                "Huihui-HY-MT1.5-7B-abliterated",
            )
    else:
        # quality-16gb and max-24gb
        if target_lang == TargetLang.ZH_HK:
            preferred_ids = ("Huihui-Qwen3-8B-abliterated-v2",)
        else:
            preferred_ids = (
                "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive",
                "Huihui-Qwen3-8B-abliterated-v2",
                "Huihui-HY-MT1.5-7B-abliterated",
            )

    chosen: CatalogModel | None = None
    for candidate_id in preferred_ids:
        entry = find_catalog_model(candidate_id, stage="llm", catalog=cat)
        if entry is None or not (entry.nsfw_safe or "nsfw" in entry.domains):
            continue
        if target_lang == TargetLang.JA or target_lang in entry.targets:
            chosen = entry
            break

    if chosen is None:
        nsfw_llms = [
            m
            for m in cat.models
            if m.stage == "llm"
            and (m.nsfw_safe or "nsfw" in m.domains)
            and (target_lang == TargetLang.JA or target_lang in m.targets)
        ]
        if nsfw_llms:
            chosen = min(nsfw_llms, key=lambda m: m.vram_gb)

    if chosen is None:
        return preset.llm_model, preset.llm_batch_size, preset.disable_qwen3_thinking

    rec_batch = chosen.recommended_batch_size or preset.llm_batch_size
    if preset.name == "lite-cpu":
        rec_batch = min(rec_batch, preset.llm_batch_size)
    disable_thinking = (
        "qwen3_thinking" in chosen.quirks
        or ("qwen3" in chosen.id.lower() and "asr" not in chosen.id.lower())
    )
    return chosen.id, rec_batch, disable_thinking


def _is_qwen3_thinking_disabled(extra_body: dict[str, Any]) -> bool:
    if extra_body.get("enable_thinking") is False:
        return True
    chat_kwargs = extra_body.get("chat_template_kwargs")
    return isinstance(chat_kwargs, dict) and chat_kwargs.get("enable_thinking") is False


def check_config_quirks(
    config: KotosubConfig,
    *,
    catalog: ModelCatalog | None = None,
) -> tuple[CatalogQuirkWarning, ...]:
    """Check `KotosubConfig` against known model/mode catalog guardrails."""
    cat = catalog if catalog is not None else load_catalog()
    warnings: list[CatalogQuirkWarning] = []

    llm_model = config.llm.local.model
    llm_lower = llm_model.strip().lower()
    batch_size = config.llm.local.batch_size
    matched_llm = find_catalog_model(llm_model, stage="llm", catalog=cat)

    # 1. TranslateGemma incompatibility guardrail (rejects system role & JSON batching)
    is_translategemma = (
        "translategemma" in llm_lower
        or "translate-gemma" in llm_lower
    )
    if is_translategemma:
        warnings.append(
            CatalogQuirkWarning(
                code="QUIRK_TRANSLATEGEMMA_INCOMPATIBLE",
                model=llm_model,
                message=(
                    f"Model {llm_model!r} uses a TranslateGemma chat template that rejects "
                    "system messages and structured JSON batching required by kotosub."
                ),
                suggestion=(
                    "Switch to a general-instruct local model such as Qwen3-4B/8B/14B or "
                    "Gemma-4-26B-A4B (see `kotosub models --stage llm`)."
                ),
            )
        )
    elif (
        matched_llm is not None
        and matched_llm.max_batch_size is not None
        and batch_size > matched_llm.max_batch_size
    ):
        rec_batch = matched_llm.recommended_batch_size or matched_llm.max_batch_size
        warnings.append(
            CatalogQuirkWarning(
                code="QUIRK_BATCH_SIZE_EXCEEDED",
                model=llm_model,
                message=(
                    f"Configured [llm.local].batch_size ({batch_size}) exceeds the recommended "
                    f"maximum ({matched_llm.max_batch_size}) for {matched_llm.id}."
                ),
                suggestion=f"Lower [llm.local].batch_size to {rec_batch}.",
            )
        )

    # 2. Qwen3 / Qwen3.5 & Gemma 4 thinking mode guardrails
    is_qwen3_llm = (
        ("qwen3" in llm_lower and "asr" not in llm_lower)
        or (matched_llm is not None and "qwen3_thinking" in matched_llm.quirks)
    )
    if is_qwen3_llm and not _is_qwen3_thinking_disabled(config.llm.local.extra_body):
        warnings.append(
            CatalogQuirkWarning(
                code="QUIRK_QWEN3_THINKING_ENABLED",
                model=llm_model,
                message=(
                    f"Model {llm_model!r} appears to be a Qwen3 model, but thinking mode is not "
                    "explicitly disabled in [llm.local.extra_body]."
                ),
                suggestion=(
                    "Add `chat_template_kwargs = { enable_thinking = false }` under "
                    "[llm.local.extra_body] to prevent <think> leakage and improve throughput."
                ),
            )
        )

    is_gemma4_llm = (
        "gemma-4" in llm_lower
        or "gemma4" in llm_lower
        or (matched_llm is not None and "gemma4_thinking" in matched_llm.quirks)
    )
    if is_gemma4_llm and not _is_qwen3_thinking_disabled(config.llm.local.extra_body):
        warnings.append(
            CatalogQuirkWarning(
                code="QUIRK_GEMMA4_THINKING_ENABLED",
                model=llm_model,
                message=(
                    f"Model {llm_model!r} appears to be a Gemma 4 model, but thinking mode is not "
                    "explicitly disabled in [llm.local.extra_body]."
                ),
                suggestion=(
                    "Add `chat_template_kwargs = { enable_thinking = false }` under "
                    "[llm.local.extra_body] (and pass `--jinja` to llama-server) to prevent "
                    "thought-channel leakage and improve throughput."
                ),
            )
        )

    # 3. Sakura zh-Hans specialist target mismatch
    if (
        "sakura" in llm_lower
        and config.defaults.target_lang not in (TargetLang.ZH_HANS, TargetLang.JA)
    ):
        warnings.append(
            CatalogQuirkWarning(
                code="QUIRK_SAKURA_TARGET_MISMATCH",
                model=llm_model,
                message=(
                    f"Model {llm_model!r} is specialized for Simplified Chinese (zh-Hans), "
                    f"but target_lang is {config.defaults.target_lang.value!r}."
                ),
                suggestion=(
                    "Switch to Qwen3, HY-MT1.5, or Gemma-4 for "
                    f"{config.defaults.target_lang.value}."
                ),
            )
        )

    # 4. ASMR mode guardrails
    if config.defaults.mode == OperatingMode.ASMR:
        if config.ingest.separator != SeparatorMode.NONE:
            warnings.append(
                CatalogQuirkWarning(
                    code="QUIRK_ASMR_SEPARATOR_ACTIVE",
                    model=config.ingest.separator.value,
                    message=(
                        f"Operating mode is 'asmr', but audio separator is set to "
                        f"{config.ingest.separator.value!r}."
                    ),
                    suggestion=(
                        "Use separator = 'none' in ASMR mode so whispers and close-mic breaths "
                        "are not stripped."
                    ),
                )
            )
        if config.effective_frontier_enabled():
            warnings.append(
                CatalogQuirkWarning(
                    code="QUIRK_ASMR_FRONTIER_ENABLED",
                    model=config.llm.frontier.model,
                    message=(
                        "Operating mode is 'asmr' with [llm.frontier].enabled = true; "
                        "hosted frontier models may refuse intimate or roleplay audio."
                    ),
                    suggestion=(
                        "Consider --no-escalate and a local model "
                        "(e.g. Qwen3-8B/14B, Huihui-Qwen3-8B-abliterated-v2, or HY-MT1.5)."
                    ),
                )
            )

    # 5. Orthogonal NSFW guardrails
    if config.defaults.nsfw and config.defaults.target_lang != TargetLang.JA:
        if not is_localhost_url(config.llm.local.base_url):
            warnings.append(
                CatalogQuirkWarning(
                    code="QUIRK_NSFW_NON_LOCALHOST_ENDPOINT",
                    model=llm_model,
                    message=(
                        f"NSFW mode is enabled, but [llm.local].base_url "
                        f"({config.llm.local.base_url!r}) points to a non-localhost endpoint."
                    ),
                    suggestion=(
                        "Point [llm.local].base_url at a local server "
                        "(e.g. http://127.0.0.1:8080/v1) so intimate transcripts never leave "
                        "your machine."
                    ),
                )
            )
        if config.effective_frontier_enabled() and not is_localhost_url(
            config.llm.frontier.base_url
        ):
            warnings.append(
                CatalogQuirkWarning(
                    code="QUIRK_NSFW_CLOUD_FRONTIER_ENABLED",
                    model=config.llm.frontier.model,
                    message=(
                        "NSFW mode is enabled with [nsfw].force_local_only = false and a "
                        "non-localhost [llm.frontier] endpoint enabled."
                    ),
                    suggestion=(
                        "Set [nsfw].force_local_only = true or [llm.frontier].enabled = false "
                        "to keep NSFW translation strictly local."
                    ),
                )
            )
        if not is_model_nsfw_safe(llm_model, stage="llm", catalog=cat):
            warnings.append(
                CatalogQuirkWarning(
                    code="QUIRK_NSFW_UNVERIFIED_MODEL",
                    model=llm_model,
                    message=(
                        f"NSFW mode is enabled, but [llm.local].model {llm_model!r} is not "
                        "tagged for the 'nsfw' domain in models.toml and may refuse or censor "
                        "explicit dialogue."
                    ),
                    suggestion=(
                        "Run `kotosub models --domain nsfw` to select an uncensored/abliterated "
                        "local model (e.g., Huihui-Qwen3-8B-abliterated-v2, "
                        "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive, or "
                        "Huihui-HY-MT1.5-7B-abliterated)."
                    ),
                )
            )

    return tuple(warnings)


def render_init_config_toml(
    *,
    preset: HardwarePreset,
    mode: OperatingMode = OperatingMode.VIDEO,
    target_lang: TargetLang = TargetLang.ZH_HANS,
    nsfw: bool = False,
) -> str:
    """Render a valid, well-commented starter `kotosub.toml` for `kotosub init`."""
    if nsfw:
        llm_model, llm_batch_size, disable_thinking = select_nsfw_llm_for_preset(
            preset, target_lang
        )
    else:
        llm_model = preset.llm_model
        llm_batch_size = preset.llm_batch_size
        disable_thinking = preset.disable_qwen3_thinking

    extra_body_block = (
        'chat_template_kwargs = { enable_thinking = false }\n'
        if disable_thinking
        else "# chat_template_kwargs = { enable_thinking = false }\n"
    )
    formats_line = (
        'formats = ["lrc", "vtt"]' if mode == OperatingMode.ASMR else 'formats = ["ass", "srt"]'
    )
    nsfw_flag = " --nsfw" if nsfw else ""
    init_cmd = (
        f"kotosub init --preset {preset.name} --mode {mode.value}{nsfw_flag} "
        f"-t {target_lang.value}"
    )
    nsfw_bool_str = "true" if nsfw else "false"
    return f'''# Generated by `{init_cmd}`
# Hardware target: {preset.target_machine}
# Recommended separator: {preset.separator_note}

[defaults]
mode = "{mode.value}"
nsfw = {nsfw_bool_str}
target_lang = "{target_lang.value}"
source_track = "off"
bilingual_order = "target_top"
{formats_line}
lyrics_mode = "combined"
cache_dir = ".kotosub_cache"

[preflight]
enabled = true
mode = "fast"
fail_on_warn = false
write_markdown_report = true
probe_clip_seconds = 3.0

[ingest]
ffmpeg_bin = "ffmpeg"
sample_rate = 16000
separator = "{preset.separator.value}"
separator_cmd = ""

[asmr]
separator = "none"
binaural_mode = "mono_mix"
whisper_audio_filter = "highpass=f=80,dynaudnorm=f=150:g=15"
vad_threshold = 0.25
escalate_low_asr_confidence = false
default_formats = ["lrc", "vtt"]
lrc_bilingual_style = "same_timestamp"

[nsfw]
force_local_only = true
vocalization_policy = "compact"
video_separator = "none"
preflight_refusal_probe = true
clean_temp_wavs = true

[asr]
backend = "{preset.asr_backend}"
# For anime/ASMR/NSFW with faster-whisper, you can also set model = "anime-whisper"
# or "kotoba-whisper-v2" (kotosub resolves both shorthands automatically).
model = "{preset.asr_model}"
endpoint = "http://127.0.0.1:8000/v1"
api_key_env = ""
language = "ja"
word_timestamps = true
low_confidence_threshold = 0.65
vad_threshold = 0.5

[segment]
filter_hallucinations = true
resegment_clauses = true
min_pause_ms = 250
max_cue_duration_ms = 6000
max_cue_chars_ja = 28

[llm.local]
base_url = "http://127.0.0.1:8080/v1"
api_key_env = ""
model = "{llm_model}"
temperature = 0.2
timeout_s = 120.0
batch_size = {llm_batch_size}
context_window = 3
resume_checkpoints = true

[llm.local.extra_body]
{extra_body_block}
[llm.frontier]
enabled = false
base_url = "https://api.openai.com/v1"
api_key_env = "KOTOSUB_FRONTIER_API_KEY"
model = "gpt-5-mini"
temperature = 0.2
timeout_s = 120.0
batch_escalate_threshold = 0.75
escalate_low_asr_confidence = true
max_retries = 1

[verify]
max_cps_zh = 12.0
max_cps_en = 20.0
max_cps_ja = 10.0
budget_headroom = 1.15
max_jp_leak_ratio = 0.05
check_zh_script_purity = true
enforce_strict_bindings = true
detect_llm_refusal = true

[subtitles.ass]
auto_video_resolution = true
fallback_res_x = 1920
fallback_res_y = 1080
max_line_visual_width = 42
font_zh_hans = "Noto Sans CJK SC"
font_zh_hant = "Noto Sans CJK TC"
font_zh_hk = "Noto Sans CJK HK"
font_ja = "Noto Sans CJK JP"
font_en = "Noto Sans"
dialogue_size = 54
dialogue_alignment = 2
lyrics_size = 44
lyrics_alignment = 8
source_scale = 0.78
'''


def render_init_binding_yaml() -> str:
    """Render a starter `binding.yaml` file for `kotosub init`."""
    return '''version: 1
meta:
  name: "starter-bindings"

defaults:
  strict: true
  match_mode: "exact"

context_notes:
  - "Keep character tone and pronouns consistent across dialogue lines."

simple:
  学園祭:
    zh-Hans: 学园祭
    zh-Hant: 學園祭
    en: School Festival

entries:
  - canonical: "星野光"
    asr_aliases: ["星野ひかり", "ほしのひかり", "星野ヒカリ"]
    zh: "星野光"
    en: "Hikari Hoshino"
    note: "Protagonist; keep family-given order in Chinese."
    strict: true
    match_mode: "exact"

  - canonical: "光"
    zh: "光"
    en: "Hikari"
    note: "First name only; boundary mode avoids matching inside 観光 or 光景."
    strict: false
    match_mode: "boundary"

  - canonical: "タクシー"
    zh-Hans: "出租车"
    zh-Hant: "計程車"
    zh-HK: "的士"
    en: "taxi"
'''
