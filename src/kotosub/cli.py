"""Typer CLI entrypoint with deterministic exit codes and strict stdout/stderr isolation."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated, Any

import typer

from kotosub import __version__
from kotosub.adapters.asr_http import HttpAsrClient
from kotosub.adapters.asr_whisper import WhisperAsrEngine
from kotosub.adapters.base import AsrEngine, LlmClient
from kotosub.adapters.ffmpeg import ffmpeg_health_check
from kotosub.adapters.llm_openai import OpenAiLlmClient
from kotosub.adapters.separator import create_separator
from kotosub.bindings.loader import load_bindings
from kotosub.bindings.matcher import diagnose_bindings
from kotosub.catalog import (
    VALID_PRESETS,
    check_config_quirks,
    filter_models,
    get_preset,
    render_init_binding_yaml,
    render_init_config_toml,
)
from kotosub.config import CliOverrides, discover_config_path, load_config, parse_formats_spec
from kotosub.events import EventEmitter
from kotosub.languages import TargetLang, resolve_language
from kotosub.models import (
    BilingualOrder,
    BinauralMode,
    ConfigError,
    ExitCode,
    IngestError,
    KotosubError,
    LyricsMode,
    OperatingMode,
    PreflightMode,
    SeparatorMode,
    SourceTrackMode,
    VocalizationPolicy,
)
from kotosub.pipeline import (
    BatchRunOutcome,
    SingleRunOutcome,
    retranslate_pipeline,
    run_pipeline,
)
from kotosub.smoketest import PipelineAdapters, run_smoketest

app = typer.Typer(
    name="kotosub",
    help="Deterministic Japanese subtitle compiler.",
    no_args_is_help=True,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
)

_DOCTOR_HTTP_TIMEOUT_S = 1.5


def _build_cli_adapters() -> PipelineAdapters | None:
    """Factory hook for runtime adapters (overrideable in tests)."""
    return None


def _err(message: str = "") -> None:
    """Write human-readable output strictly to `stderr`."""
    typer.echo(message, err=True)


def _stdout_json(payload: Any) -> None:
    """Write machine-readable JSON output exclusively to `stdout`."""
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()


def _parse_operating_mode(raw: str) -> OperatingMode:
    try:
        return OperatingMode(raw.strip().lower())
    except ValueError as exc:
        raise ConfigError(f"Unsupported mode {raw!r}. Valid values: video, asmr.") from exc


def _parse_vocalization_policy(raw: str) -> VocalizationPolicy:
    try:
        return VocalizationPolicy(raw.strip().lower())
    except ValueError as exc:
        valid = ", ".join(p.value for p in VocalizationPolicy)
        raise ConfigError(
            f"Unsupported vocalization policy {raw!r}. Valid values: {valid}."
        ) from exc


def _parse_binaural_mode(raw: str) -> BinauralMode:
    try:
        return BinauralMode(raw.strip().lower())
    except ValueError as exc:
        valid = ", ".join(m.value for m in BinauralMode)
        raise ConfigError(
            f"Unsupported binaural mode {raw!r}. Valid values: {valid}."
        ) from exc


def _parse_lyrics_mode(raw: str) -> LyricsMode:
    try:
        return LyricsMode(raw.strip().lower())
    except ValueError as exc:
        valid = ", ".join(m.value for m in LyricsMode)
        raise ConfigError(f"Unsupported lyrics mode {raw!r}. Valid values: {valid}.") from exc


def _parse_source_track(raw: str) -> SourceTrackMode:
    try:
        return SourceTrackMode(raw.strip().lower())
    except ValueError as exc:
        valid = ", ".join(m.value for m in SourceTrackMode)
        raise ConfigError(
            f"Unsupported source track mode {raw!r}. Valid values: {valid}."
        ) from exc


def _parse_bilingual_order(raw: str) -> BilingualOrder:
    try:
        return BilingualOrder(raw.strip().lower())
    except ValueError as exc:
        valid = ", ".join(m.value for m in BilingualOrder)
        raise ConfigError(
            f"Unsupported bilingual order {raw!r}. Valid values: {valid}."
        ) from exc


def _parse_separator_mode(raw: str) -> SeparatorMode:
    try:
        return SeparatorMode(raw.strip().lower())
    except ValueError as exc:
        valid = ", ".join(m.value for m in SeparatorMode)
        raise ConfigError(f"Unsupported separator {raw!r}. Valid values: {valid}.") from exc


def _parse_preflight_mode(raw: str) -> PreflightMode:
    try:
        return PreflightMode(raw.strip().lower())
    except ValueError as exc:
        valid = ", ".join(m.value for m in PreflightMode)
        raise ConfigError(
            f"Unsupported preflight mode {raw!r}. Valid values: {valid}."
        ) from exc


def _parse_smoketest_mode(raw: str) -> PreflightMode:
    normalized = raw.strip().lower()
    if normalized not in ("fast", "full"):
        raise ConfigError(f"Unsupported smoketest mode {raw!r}. Valid values: fast, full.")
    return PreflightMode(normalized)


def _parse_target(raw: str) -> TargetLang:
    try:
        return resolve_language(raw)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _print_single_outcome(outcome: SingleRunOutcome) -> None:
    report = outcome.report
    _err(
        f"kotosub {report.status.value.upper()} "
        f"(mode={report.operating_mode.value}, target={report.target_lang.value}, "
        f"cues={report.total_cues}, flagged={report.flagged_cues_count}, "
        f"asr_cached={report.asr_cached}, exit_code={int(outcome.exit_code)})"
    )
    if outcome.smoketest_json_path and outcome.exit_code == ExitCode.PREFLIGHT_FAILED:
        _err(f"  Smoketest JSON: {outcome.smoketest_json_path}")
    if outcome.smoketest_md_path and outcome.exit_code == ExitCode.PREFLIGHT_FAILED:
        _err(f"  Smoketest MD  : {outcome.smoketest_md_path}")
    for path in outcome.output_paths:
        _err(f"  Output: {path}")
    if report.error_message:
        _err(f"  Detail: {report.error_message}")


def _print_batch_outcome(outcome: BatchRunOutcome) -> None:
    batch = outcome.batch_report
    _err(
        f"kotosub batch {batch.status.value.upper()} "
        f"(mode={batch.operating_mode.value}, target={batch.target_lang.value}, "
        f"tracks={batch.total_tracks}, succeeded={batch.succeeded_tracks}, "
        f"flagged={batch.flagged_tracks}, failed={batch.failed_tracks}, "
        f"total_cues={batch.total_cues}, flagged_cues={batch.total_flagged_cues}, "
        f"exit_code={int(outcome.exit_code)})"
    )
    if outcome.smoketest_json_path and outcome.exit_code == ExitCode.PREFLIGHT_FAILED:
        _err(f"  Smoketest JSON: {outcome.smoketest_json_path}")
    if outcome.smoketest_md_path and outcome.exit_code == ExitCode.PREFLIGHT_FAILED:
        _err(f"  Smoketest MD  : {outcome.smoketest_md_path}")
    _err(f"  Batch report  : {outcome.batch_report_path}")


def _get_version() -> str:
    """Resolve installed package version from metadata with fallback to `__version__`."""
    try:
        return package_version("kotosub")
    except PackageNotFoundError:
        return __version__


def _version_callback(value: bool) -> None:
    if value:
        _err(f"kotosub {_get_version()}")
        raise typer.Exit(code=int(ExitCode.OK))


@app.callback()
def _root_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            help="Show kotosub version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """kotosub CLI root options."""
    _ = version


@app.command("run")
def cmd_run(
    input_path: Annotated[
        Path,
        typer.Argument(
            help="Input video/audio file, .srt/.ass subtitle file, or directory of tracks."
        ),
    ],
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Operating mode profile: video | asmr."),
    ] = None,
    nsfw: Annotated[
        bool | None,
        typer.Option(
            "--nsfw/--no-nsfw",
            help=(
                "Orthogonal NSFW content-policy modifier (local-only lock, refusal probe, "
                "vocalization filter, temp WAV cleanup)."
            ),
        ),
    ] = None,
    vocalization_policy: Annotated[
        str | None,
        typer.Option(
            "--vocalization-policy",
            help="Stage 2.5 repetitive vocalization handling: drop | compact | keep.",
        ),
    ] = None,
    binaural_mode: Annotated[
        str | None,
        typer.Option(
            "--binaural-mode",
            help="ASMR stereo channel handling: mono_mix | left | right | dual_merge.",
        ),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option(
            "-t",
            "--target",
            help="Target language or alias (zh-Hans, zh-Hant, zh-HK, en, ja, cn, tw, hk, jp).",
        ),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option("-o", "--out-dir", help="Output directory for subtitles and reports."),
    ] = None,
    formats: Annotated[
        str | None,
        typer.Option(
            "-f",
            "--format",
            help="Output format(s): srt | ass | lrc | vtt | both | all (comma-separated).",
        ),
    ] = None,
    lyrics_mode: Annotated[
        str | None,
        typer.Option("--lyrics-mode", help="Lyrics output layout: combined | separate | off."),
    ] = None,
    lyrics_range: Annotated[
        list[str] | None,
        typer.Option(
            "--lyrics-range",
            help="Deterministic OP/ED/insert song range MM:SS-MM:SS (repeatable).",
        ),
    ] = None,
    source_track: Annotated[
        str | None,
        typer.Option(
            "--source-track",
            help="Japanese source track mode: off | bilingual | separate.",
        ),
    ] = None,
    bilingual_order: Annotated[
        str | None,
        typer.Option(
            "--bilingual-order",
            help="Bilingual line stacking order: target_top | source_top.",
        ),
    ] = None,
    binding: Annotated[
        list[Path] | None,
        typer.Option(
            "-b",
            "--binding",
            help="Binding YAML/TOML file (repeatable; merges left-to-right).",
        ),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("-c", "--config", help="Explicit path to config.toml / kotosub.toml."),
    ] = None,
    separator: Annotated[
        str | None,
        typer.Option("--separator", help="Audio separator: none | 2pass | custom | 3stem."),
    ] = None,
    preflight: Annotated[
        str | None,
        typer.Option("--preflight", help="Pre-flight smoke test depth: fast | full | off."),
    ] = None,
    skip_preflight: Annotated[
        bool,
        typer.Option("--skip-preflight", help="Skip the automatic pre-flight smoke test gate."),
    ] = False,
    fail_on_warn: Annotated[
        bool | None,
        typer.Option(
            "--fail-on-warn/--no-fail-on-warn",
            help="Treat pre-flight warnings as failures.",
        ),
    ] = None,
    force_asr: Annotated[
        bool,
        typer.Option("--force-asr", help="Ignore existing ASR cache and re-transcribe audio."),
    ] = False,
    no_escalate: Annotated[
        bool,
        typer.Option("--no-escalate", help="Disable frontier LLM escalation for this run."),
    ] = False,
    no_resume: Annotated[
        bool,
        typer.Option(
            "--no-resume",
            help="Ignore existing per-batch translation checkpoints and re-translate.",
        ),
    ] = False,
    json_events: Annotated[
        bool,
        typer.Option("--json-events", help="Emit structured NDJSON progress events to stdout."),
    ] = False,
) -> None:
    """Run the full deterministic subtitle compilation pipeline (Pre-Flight -> Stages 1-7)."""
    overrides = CliOverrides(
        mode=_parse_operating_mode(mode) if mode is not None else None,
        nsfw=nsfw,
        vocalization_policy=(
            _parse_vocalization_policy(vocalization_policy)
            if vocalization_policy is not None
            else None
        ),
        binaural_mode=_parse_binaural_mode(binaural_mode) if binaural_mode is not None else None,
        target_lang=_parse_target(target) if target is not None else None,
        formats=parse_formats_spec(formats) if formats is not None else None,
        lyrics_mode=_parse_lyrics_mode(lyrics_mode) if lyrics_mode is not None else None,
        source_track=_parse_source_track(source_track) if source_track is not None else None,
        bilingual_order=(
            _parse_bilingual_order(bilingual_order) if bilingual_order is not None else None
        ),
        separator=_parse_separator_mode(separator) if separator is not None else None,
        preflight_mode=_parse_preflight_mode(preflight) if preflight is not None else None,
        skip_preflight=True if skip_preflight else None,
        fail_on_warn=fail_on_warn,
        no_escalate=True if no_escalate else None,
        no_resume=True if no_resume else None,
    )
    loaded = load_config(config, cli_overrides=overrides)
    emitter = EventEmitter(enabled=json_events)
    adapters = _build_cli_adapters()

    outcome = run_pipeline(
        input_path,
        config=loaded,
        binding_paths=binding or (),
        out_dir=out_dir,
        lyrics_ranges=lyrics_range or (),
        force_asr=force_asr,
        emitter=emitter,
        adapters=adapters,
    )

    if isinstance(outcome, BatchRunOutcome):
        _print_batch_outcome(outcome)
    else:
        _print_single_outcome(outcome)

    if outcome.exit_code != ExitCode.OK:
        raise typer.Exit(code=int(outcome.exit_code))


@app.command("retranslate")
def cmd_retranslate(
    input_path: Annotated[
        Path,
        typer.Argument(help="Original media file with cached ASR or direct *.asr.json path."),
    ],
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Operating mode profile: video | asmr."),
    ] = None,
    nsfw: Annotated[
        bool | None,
        typer.Option(
            "--nsfw/--no-nsfw",
            help="Orthogonal NSFW content-policy modifier (local-only lock, refusal probe).",
        ),
    ] = None,
    vocalization_policy: Annotated[
        str | None,
        typer.Option(
            "--vocalization-policy",
            help="Stage 2.5 repetitive vocalization handling: drop | compact | keep.",
        ),
    ] = None,
    binaural_mode: Annotated[
        str | None,
        typer.Option(
            "--binaural-mode",
            help="ASMR binaural mode matching the cached ASR key.",
        ),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option(
            "-t",
            "--target",
            help="Target language or alias (zh-Hans, zh-Hant, zh-HK, en, ja, cn, tw, hk, jp).",
        ),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option("-o", "--out-dir", help="Output directory for subtitles and reports."),
    ] = None,
    formats: Annotated[
        str | None,
        typer.Option(
            "-f",
            "--format",
            help="Output format(s): srt | ass | lrc | vtt | both | all (comma-separated).",
        ),
    ] = None,
    lyrics_mode: Annotated[
        str | None,
        typer.Option("--lyrics-mode", help="Lyrics output layout: combined | separate | off."),
    ] = None,
    lyrics_range: Annotated[
        list[str] | None,
        typer.Option(
            "--lyrics-range",
            help="Deterministic OP/ED/insert song range MM:SS-MM:SS (repeatable).",
        ),
    ] = None,
    source_track: Annotated[
        str | None,
        typer.Option(
            "--source-track",
            help="Japanese source track mode: off | bilingual | separate.",
        ),
    ] = None,
    bilingual_order: Annotated[
        str | None,
        typer.Option(
            "--bilingual-order",
            help="Bilingual line stacking order: target_top | source_top.",
        ),
    ] = None,
    binding: Annotated[
        list[Path] | None,
        typer.Option(
            "-b",
            "--binding",
            help="Binding YAML/TOML file (repeatable; merges left-to-right).",
        ),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("-c", "--config", help="Explicit path to config.toml / kotosub.toml."),
    ] = None,
    separator: Annotated[
        str | None,
        typer.Option("--separator", help="Separator mode matching cached ASR key."),
    ] = None,
    preflight: Annotated[
        str | None,
        typer.Option("--preflight", help="Pre-flight smoke test depth: fast | full | off."),
    ] = None,
    skip_preflight: Annotated[
        bool,
        typer.Option("--skip-preflight", help="Skip the automatic pre-flight smoke test gate."),
    ] = False,
    fail_on_warn: Annotated[
        bool | None,
        typer.Option(
            "--fail-on-warn/--no-fail-on-warn",
            help="Treat pre-flight warnings as failures.",
        ),
    ] = None,
    no_escalate: Annotated[
        bool,
        typer.Option("--no-escalate", help="Disable frontier LLM escalation for this run."),
    ] = False,
    no_resume: Annotated[
        bool,
        typer.Option(
            "--no-resume",
            help="Ignore existing per-batch translation checkpoints and re-translate.",
        ),
    ] = False,
    json_events: Annotated[
        bool,
        typer.Option("--json-events", help="Emit structured NDJSON progress events to stdout."),
    ] = False,
) -> None:
    """Re-translate directly from an existing cached `*.asr.json` (Pre-Flight + Stages 3-7)."""
    overrides = CliOverrides(
        mode=_parse_operating_mode(mode) if mode is not None else None,
        nsfw=nsfw,
        vocalization_policy=(
            _parse_vocalization_policy(vocalization_policy)
            if vocalization_policy is not None
            else None
        ),
        binaural_mode=_parse_binaural_mode(binaural_mode) if binaural_mode is not None else None,
        target_lang=_parse_target(target) if target is not None else None,
        formats=parse_formats_spec(formats) if formats is not None else None,
        lyrics_mode=_parse_lyrics_mode(lyrics_mode) if lyrics_mode is not None else None,
        source_track=_parse_source_track(source_track) if source_track is not None else None,
        bilingual_order=(
            _parse_bilingual_order(bilingual_order) if bilingual_order is not None else None
        ),
        separator=_parse_separator_mode(separator) if separator is not None else None,
        preflight_mode=_parse_preflight_mode(preflight) if preflight is not None else None,
        skip_preflight=True if skip_preflight else None,
        fail_on_warn=fail_on_warn,
        no_escalate=True if no_escalate else None,
        no_resume=True if no_resume else None,
    )
    loaded = load_config(config, cli_overrides=overrides)
    emitter = EventEmitter(enabled=json_events)
    adapters = _build_cli_adapters()

    outcome = retranslate_pipeline(
        input_path,
        config=loaded,
        binding_paths=binding or (),
        out_dir=out_dir,
        lyrics_ranges=lyrics_range or (),
        emitter=emitter,
        adapters=adapters,
    )
    _print_single_outcome(outcome)

    if outcome.exit_code != ExitCode.OK:
        raise typer.Exit(code=int(outcome.exit_code))


@app.command("init")
def cmd_init(
    mode: Annotated[
        str,
        typer.Option("--mode", help="Operating mode profile: video | asmr."),
    ] = "video",
    nsfw: Annotated[
        bool,
        typer.Option(
            "--nsfw/--no-nsfw",
            help=(
                "Scaffold NSFW defaults (`nsfw = true`, `[nsfw]` section, local-only lock) "
                "and select an uncensored local model matching `--preset` and `-t`."
            ),
        ),
    ] = False,
    preset: Annotated[
        str,
        typer.Option(
            "--preset",
            help=f"Hardware tier preset: {' | '.join(VALID_PRESETS)}.",
        ),
    ] = "quality-16gb",
    target: Annotated[
        str,
        typer.Option("-t", "--target", help="Target language or alias (e.g. zh-Hans, tw, en, ja)."),
    ] = "zh-Hans",
    out_dir: Annotated[
        Path,
        typer.Option("-o", "--out-dir", help="Directory to write kotosub.toml and binding.yaml."),
    ] = Path("."),
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite existing kotosub.toml / binding.yaml files."),
    ] = False,
) -> None:
    """Scaffold pre-tuned `kotosub.toml` and starter `binding.yaml`."""
    resolved_mode = _parse_operating_mode(mode)
    resolved_target = _parse_target(target)
    hw_preset = get_preset(preset)

    out_dir.mkdir(parents=True, exist_ok=True)
    config_file = out_dir / "kotosub.toml"
    binding_file = out_dir / "binding.yaml"

    if not force:
        existing = [str(p) for p in (config_file, binding_file) if p.exists()]
        if existing:
            raise ConfigError(
                f"Refusing to overwrite existing file(s): {', '.join(existing)}. "
                "Pass --force to overwrite."
            )

    config_file.write_text(
        render_init_config_toml(
            preset=hw_preset,
            mode=resolved_mode,
            target_lang=resolved_target,
            nsfw=nsfw,
        ),
        encoding="utf-8",
    )
    binding_file.write_text(render_init_binding_yaml(), encoding="utf-8")

    nsfw_suffix = ", nsfw=true" if nsfw else ""
    _err(
        f"Created {config_file} "
        f"(preset={hw_preset.name}, mode={resolved_mode.value}{nsfw_suffix}, "
        f"target={resolved_target.value})"
    )
    _err(f"Created {binding_file}")
    _err("Next steps: run `kotosub doctor` or `kotosub smoketest --mode fast -b binding.yaml`.")


@app.command("models")
def cmd_models(
    stage: Annotated[
        str,
        typer.Option("--stage", help="Pipeline stage: llm | asr | separator | all."),
    ] = "all",
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Filter by target language or alias."),
    ] = None,
    vram: Annotated[
        float | None,
        typer.Option("--vram", help="Maximum VRAM budget in GB (0 for CPU-friendly only)."),
    ] = None,
    domain: Annotated[
        str | None,
        typer.Option("--domain", help="Domain tag: general | anime | lyrics | asmr | nsfw."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON model catalog to stdout."),
    ] = False,
) -> None:
    """List curated local models filtered by stage, language, VRAM, and domain."""
    models = filter_models(stage=stage, target=target, vram_gb=vram, domain=domain)

    if json_output:
        payload = [m.model_dump(mode="json") for m in models]
        _stdout_json(payload)
        return

    if not models:
        _err("No models matched the selected filters.")
        return

    id_width = max(30, max(len(m.id) for m in models) + 1)
    targets_width = max(26, max(len(",".join(t.value for t in m.targets)) for m in models) + 1)
    domains_width = max(26, max(len(",".join(m.domains)) for m in models) + 1)
    header = (
        f"{'ID':<{id_width}} {'STAGE':<10} {'VRAM':>6}  "
        f"{'TARGETS':<{targets_width}} {'DOMAINS':<{domains_width}} {'FIT'}"
    )
    _err(header)
    _err("-" * len(header))
    for m in models:
        targets_str = ",".join(t.value for t in m.targets)
        domains_str = ",".join(m.domains)
        vram_str = f"{m.vram_gb:.1f}GB"
        _err(
            f"{m.id:<{id_width}} {m.stage:<10} {vram_str:>6}  "
            f"{targets_str:<{targets_width}} {domains_str:<{domains_width}} {m.best_fit}"
        )


@app.command("check-bindings")
def cmd_check_bindings(
    binding: Annotated[
        list[Path],
        typer.Option(
            "-b",
            "--binding",
            help="Binding YAML/TOML file (repeatable; merges left-to-right).",
        ),
    ],
    target: Annotated[
        str | None,
        typer.Option("-t", "--target", help="Target language or alias for coverage/script checks."),
    ] = None,
) -> None:
    """Validate stacked YAML/TOML bindings and report overrides and diagnostics."""
    resolved_target = _parse_target(target) if target is not None else None
    merged = load_bindings(binding)
    diagnostics = diagnose_bindings(merged, target=resolved_target)

    _err(
        f"Loaded {len(merged.source_files)} binding file(s) "
        f"(combined_hash={merged.combined_hash[:12]}):"
    )
    for src in merged.source_files:
        _err(f"  - {src} (sha256={merged.source_hashes.get(src, '')[:12]})")

    _err("")
    _err(f"Active entries ({len(merged.entries)}):")
    for entry in merged.entries:
        if resolved_target is not None:
            resolved_val = entry.resolve_target(resolved_target)
            target_summary = (
                f"{resolved_target.value}={resolved_val!r}"
                if resolved_val is not None
                else f"{resolved_target.value}=<MISSING>"
            )
        else:
            parts: list[str] = []
            if entry.zh is not None:
                parts.append(f"zh={entry.zh}")
            if entry.zh_hans is not None:
                parts.append(f"zh-Hans={entry.zh_hans}")
            if entry.zh_hant is not None:
                parts.append(f"zh-Hant={entry.zh_hant}")
            if entry.zh_hk is not None:
                parts.append(f"zh-HK={entry.zh_hk}")
            if entry.en is not None:
                parts.append(f"en={entry.en}")
            target_summary = ", ".join(parts) if parts else "<no targets>"
        aliases_str = f" aliases={list(entry.asr_aliases)}" if entry.asr_aliases else ""
        _err(
            f"  - {entry.canonical} -> {target_summary} "
            f"[strict={entry.strict}, match_mode={entry.match_mode.value}]{aliases_str}"
        )

    if merged.disabled_canonicals:
        _err("")
        disabled_list = ", ".join(merged.disabled_canonicals)
        _err(f"Disabled entries ({len(merged.disabled_canonicals)}): {disabled_list}")

    if merged.context_notes:
        _err("")
        _err(f"Context notes ({len(merged.context_notes)}):")
        for note in merged.context_notes:
            _err(f"  * {note}")

    overrides = [rec for rec in merged.override_trace if rec.action != "added"]
    if overrides:
        _err("")
        _err(f"Override trace ({len(overrides)}):")
        for rec in overrides:
            fields = ", ".join(rec.changed_fields) if rec.changed_fields else "none"
            prev = f" (over {rec.previous_source})" if rec.previous_source else ""
            _err(f"  - {rec.canonical}: {rec.action} by {rec.source_file}{prev} [{fields}]")

    _err("")
    if diagnostics:
        _err(f"Diagnostics ({len(diagnostics)} warning(s)):")
        for diag in diagnostics:
            _err(f"  [{diag.code}] {diag.message}")
            if diag.suggestion:
                _err(f"    Fix: {diag.suggestion}")
    else:
        _err("Diagnostics: 0 warnings.")


@app.command("doctor")
def cmd_doctor(
    config: Annotated[
        Path | None,
        typer.Option("-c", "--config", help="Explicit path to config.toml / kotosub.toml."),
    ] = None,
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Override operating mode: video | asmr."),
    ] = None,
    nsfw: Annotated[
        bool | None,
        typer.Option("--nsfw/--no-nsfw", help="Override orthogonal NSFW content-policy modifier."),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option("-t", "--target", help="Override target language or alias."),
    ] = None,
) -> None:
    """Verify ffmpeg, separator, ASR, local LLM /v1/models, frontier keys, and catalog quirks."""
    discovered = discover_config_path(config)
    overrides = CliOverrides(
        mode=_parse_operating_mode(mode) if mode is not None else None,
        nsfw=nsfw,
        target_lang=_parse_target(target) if target is not None else None,
    )
    loaded = load_config(config, cli_overrides=overrides)
    quirks = check_config_quirks(loaded)
    adapters = _build_cli_adapters() or PipelineAdapters()

    _err("kotosub doctor")
    _err(f"  Config source : {discovered if discovered is not None else '<built-in defaults>'}")
    _err(f"  Config digest : {loaded.config_digest()[:16]}")
    _err(f"  Mode          : {loaded.defaults.mode.value}")
    if loaded.defaults.nsfw:
        _err(
            f"  NSFW          : enabled "
            f"(force_local_only={loaded.nsfw.force_local_only}, "
            f"vocalization_policy={loaded.nsfw.vocalization_policy.value})"
        )
    else:
        _err("  NSFW          : disabled")
    _err(f"  Target        : {loaded.defaults.target_lang.value}")
    _err(f"  Formats       : {', '.join(f.value for f in loaded.defaults.formats)}")

    # 1. FFmpeg
    ff_health = ffmpeg_health_check(
        loaded.ingest.ffmpeg_bin,
        which_fn=adapters.which_fn,
        runner=adapters.runner,
    )
    _err(
        f"  ffmpeg        : {'OK' if ff_health.ok else 'FAIL'} "
        f"({ff_health.message})"
    )

    # 2. Separator
    try:
        sep = (
            adapters.separator
            if adapters.separator is not None
            else create_separator(
                loaded,
                runner=adapters.runner,
                which_fn=adapters.which_fn,
            )
        )
        sep_health = sep.health_check()
        _err(
            f"  Separator     : {'OK' if sep_health.ok else 'FAIL'} "
            f"[{loaded.ingest.separator.value}] ({sep_health.message})"
        )
    except IngestError as exc:
        _err(f"  Separator     : FAIL [{loaded.ingest.separator.value}] ({exc.message})")

    # 3. ASR health
    asr_engine: AsrEngine
    if adapters.asr_engine is not None:
        asr_engine = adapters.asr_engine
    elif loaded.asr.backend == "faster-whisper":
        asr_engine = WhisperAsrEngine(loaded.asr)
    else:
        asr_engine = HttpAsrClient(loaded.asr, timeout_s=_DOCTOR_HTTP_TIMEOUT_S)
    asr_health = asr_engine.health_check()
    asr_model_warn = ""
    if (
        asr_health.ok
        and loaded.asr.backend != "faster-whisper"
        and asr_health.details.get("model_listed") is False
    ):
        asr_model_warn = (
            f" [WARN: model {loaded.asr.model!r} not listed in /v1/models]"
        )
    _err(
        f"  ASR           : {'OK' if asr_health.ok else 'FAIL'} "
        f"[{loaded.asr.backend} / {loaded.asr.model}] "
        f"({asr_health.message}){asr_model_warn}"
    )

    # 4. Local LLM /v1/models
    with contextlib.ExitStack() as stack:
        if loaded.defaults.target_lang == TargetLang.JA:
            _err("  Local LLM     : SKIPPED (target language is 'ja')")
        else:
            local_llm: LlmClient
            if adapters.local_llm is not None:
                local_llm = adapters.local_llm
            else:
                owned_local = OpenAiLlmClient(
                    base_url=loaded.llm.local.base_url,
                    model=loaded.llm.local.model,
                    api_key_env=loaded.llm.local.api_key_env,
                    temperature=loaded.llm.local.temperature,
                    timeout_s=_DOCTOR_HTTP_TIMEOUT_S,
                    extra_body=loaded.llm.local.extra_body,
                    name="doctor-local-llm",
                )
                stack.callback(owned_local.close)
                local_llm = owned_local
            llm_health = local_llm.health_check()
            llm_models_count = llm_health.details.get("models_count")
            llm_model_warn = ""
            if (
                llm_health.ok
                and isinstance(llm_models_count, int)
                and llm_models_count > 0
                and llm_health.details.get("model_listed") is False
            ):
                llm_model_warn = (
                    f" [WARN: model {loaded.llm.local.model!r} not listed in /v1/models]"
                )
            _err(
                f"  Local LLM     : {'OK' if llm_health.ok else 'FAIL'} "
                f"[{loaded.llm.local.model} @ {loaded.llm.local.base_url}, "
                f"batch_size={loaded.llm.local.batch_size}] "
                f"({llm_health.message}){llm_model_warn}"
            )

        # 5. Frontier LLM & API key
        if not loaded.effective_frontier_enabled():
            if loaded.defaults.nsfw and loaded.nsfw.force_local_only:
                _err("  Frontier LLM  : disabled (locked local-only by --nsfw)")
            else:
                _err("  Frontier LLM  : disabled")
        else:
            if loaded.llm.frontier.api_key_env:
                has_key = bool(os.environ.get(loaded.llm.frontier.api_key_env))
                _err(
                    f"  Frontier key  : {loaded.llm.frontier.api_key_env} "
                    f"({'set' if has_key else 'NOT SET'})"
                )
            frontier_llm: LlmClient
            if adapters.frontier_llm is not None:
                frontier_llm = adapters.frontier_llm
            else:
                owned_frontier = OpenAiLlmClient(
                    base_url=loaded.llm.frontier.base_url,
                    model=loaded.llm.frontier.model,
                    api_key_env=loaded.llm.frontier.api_key_env,
                    temperature=loaded.llm.frontier.temperature,
                    timeout_s=_DOCTOR_HTTP_TIMEOUT_S,
                    extra_body=loaded.llm.frontier.extra_body,
                    name="doctor-frontier-llm",
                )
                stack.callback(owned_frontier.close)
                frontier_llm = owned_frontier
            f_health = frontier_llm.health_check()
            _err(
                f"  Frontier LLM  : {'OK' if f_health.ok else 'FAIL'} "
                f"[{loaded.llm.frontier.model}] ({f_health.message})"
            )

    _err("")
    if quirks:
        _err(f"Catalog guardrails ({len(quirks)} warning(s)):")
        for quirk in quirks:
            _err(f"  WARN [{quirk.code}] {quirk.message}")
            if quirk.suggestion:
                _err(f"    Fix: {quirk.suggestion}")
    else:
        _err("Catalog guardrails: 0 warnings.")


@app.command("smoketest")
def cmd_smoketest(
    media_file: Annotated[
        Path | None,
        typer.Argument(
            help="Optional media, directory, or .srt/.ass file (uses probe_ja_2s.wav when omitted)."
        ),
    ] = None,
    mode: Annotated[
        str,
        typer.Option("--mode", help="Smoke test depth: fast | full."),
    ] = "full",
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Operating mode profile: video | asmr."),
    ] = None,
    nsfw: Annotated[
        bool | None,
        typer.Option(
            "--nsfw/--no-nsfw",
            help="Enable orthogonal NSFW content-policy modifier and Step 6 refusal probe.",
        ),
    ] = None,
    binding: Annotated[
        list[Path] | None,
        typer.Option("-b", "--binding", help="Binding YAML/TOML file (repeatable)."),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option("-t", "--target", help="Target language or alias."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("-c", "--config", help="Explicit path to config.toml / kotosub.toml."),
    ] = None,
    separator: Annotated[
        str | None,
        typer.Option(
            "--separator",
            help="Audio separator override: none | 2pass | custom | 3stem.",
        ),
    ] = None,
    out_dir: Annotated[
        Path,
        typer.Option("-o", "--out-dir", help="Directory for smoke test JSON and Markdown reports."),
    ] = Path("."),
    fail_on_warn: Annotated[
        bool | None,
        typer.Option("--fail-on-warn/--no-fail-on-warn", help="Treat warnings as failures."),
    ] = None,
    json_events: Annotated[
        bool,
        typer.Option("--json-events", help="Emit NDJSON progress events to stdout."),
    ] = False,
) -> None:
    """Run all 6 standalone smoke test checks (`fast` or `full`) and write JSON + MD reports."""
    smoketest_mode = _parse_smoketest_mode(mode)
    overrides = CliOverrides(
        mode=_parse_operating_mode(profile) if profile is not None else None,
        nsfw=nsfw,
        target_lang=_parse_target(target) if target is not None else None,
        separator=_parse_separator_mode(separator) if separator is not None else None,
        preflight_mode=smoketest_mode,
        fail_on_warn=fail_on_warn,
    )
    loaded = load_config(config, cli_overrides=overrides)
    emitter = EventEmitter(enabled=json_events)
    adapters = _build_cli_adapters()

    outcome = run_smoketest(
        loaded,
        binding_paths=binding or (),
        media_path=media_file,
        out_dir=out_dir,
        mode=smoketest_mode,
        emitter=emitter,
        write_reports=True,
        adapters=adapters,
    )

    _err(
        f"Smoketest {'PASSED' if outcome.report.passed else 'FAILED'} "
        f"(status={outcome.report.status.value}, mode={outcome.report.mode.value}, "
        f"latency={outcome.report.total_latency_ms}ms)"
    )
    for check in outcome.report.checks:
        code_suffix = f" [{check.error_code}]" if check.error_code else ""
        _err(
            f"  Step {check.step} ({check.id}): "
            f"{check.status.value.upper()}{code_suffix} - {check.message}"
        )
    if outcome.json_report_path:
        _err(f"  JSON report: {outcome.json_report_path}")
    if outcome.markdown_report_path:
        _err(f"  MD report  : {outcome.markdown_report_path}")

    if not outcome.report.passed:
        raise typer.Exit(code=int(ExitCode.PREFLIGHT_FAILED))


def run_cli(args: Sequence[str] | None = None) -> int:
    """Invoke the CLI and return a deterministic `ExitCode` integer."""
    try:
        result = app(args=list(args) if args is not None else None, standalone_mode=False)
        if isinstance(result, int):
            return result
        return int(ExitCode.OK)
    except typer.Exit as exc:
        return int(exc.exit_code)
    except typer.TyperException as exc:
        show_fn = getattr(exc, "show", None)
        if callable(show_fn):
            show_fn(file=sys.stderr)
        else:
            _err(f"CLI error: {exc}")
        return int(ExitCode.CONFIG_ERROR)
    except KotosubError as exc:
        _err(f"Error [{int(exc.exit_code)}]: {exc.message}")
        return int(exc.exit_code)
    except KeyboardInterrupt:
        _err("Aborted by user.")
        return int(ExitCode.INTERNAL_ERROR)
    except Exception as exc:
        _err(f"Unexpected internal error: {exc}")
        return int(ExitCode.INTERNAL_ERROR)


def main() -> None:
    """Console script entry point registered as `kotosub`."""
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
