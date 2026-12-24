"""Synchronized JSON and Markdown writers for `*.smoketest.report.{json,md}`."""

from __future__ import annotations

from pathlib import Path

from kotosub.models import CheckStatus, SmokeTestReport


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_smoketest_json(report: SmokeTestReport) -> str:
    """Serialize `SmokeTestReport` as pretty-printed UTF-8 JSON."""
    return report.model_dump_json(indent=2) + "\n"


def render_smoketest_markdown(report: SmokeTestReport) -> str:
    """Render a human-readable Markdown diagnostic report synchronized with JSON."""
    lines: list[str] = [
        "# kotosub Smoke Test Report",
        "",
        f"- **Overall Result:** `{'PASS' if report.passed else 'FAIL'}` "
        f"(status: `{report.status.value}`)",
        f"- **Smoke Test Mode:** `{report.mode.value}`",
        f"- **Operating Mode:** `{report.operating_mode.value}`",
        f"- **NSFW Mode:** `{report.nsfw}`",
        f"- **Target Language:** `{report.target_lang.value}`",
        f"- **Fail on Warn:** `{report.fail_on_warn}`",
    ]
    if report.media_path is not None:
        lines.append(f"- **Media Path:** `{report.media_path}`")
    if report.config_digest:
        short_digest = report.config_digest[:16]
        lines.append(f"- **Config Digest:** `{short_digest}` (`{report.config_digest}`)")
    lines.extend(
        [
            f"- **Total Latency:** `{report.total_latency_ms} ms`",
            f"- **Started At:** `{report.started_at.isoformat()}`",
            f"- **Finished At:** `{report.finished_at.isoformat()}`",
            "",
            "## Check Matrix",
            "",
            "| Step | Check ID | Name | Status | Latency (ms) | Error Code | Message |",
            "| ---: | :--- | :--- | :--- | ---: | :--- | :--- |",
        ]
    )

    for check in report.checks:
        error_code = f"`{check.error_code}`" if check.error_code else "-"
        lines.append(
            f"| {check.step} | `{_escape_md_cell(check.id)}` | {_escape_md_cell(check.name)} "
            f"| `{check.status.value.upper()}` | {check.latency_ms} | {error_code} "
            f"| {_escape_md_cell(check.message)} |"
        )

    flagged = [
        check
        for check in report.checks
        if check.status in (CheckStatus.FAIL, CheckStatus.WARN)
        or check.raw_snippet
        or check.suggested_fix
    ]
    if flagged:
        lines.extend(["", "## Diagnostics & Suggested Fixes", ""])
        for check in flagged:
            lines.append(
                f"### Step {check.step}: {check.name} (`{check.id}`) — "
                f"`{check.status.value.upper()}`"
            )
            lines.append("")
            if check.error_code:
                lines.append(f"- **Error Code:** `{check.error_code}`")
            if check.message:
                lines.append(f"- **Details:** {check.message}")
            if check.suggested_fix:
                lines.append(f"- **Suggested Fix:** {check.suggested_fix}")
            if check.raw_snippet:
                lines.extend(["", "```text", check.raw_snippet.rstrip(), "```"])
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_smoketest_reports(
    report: SmokeTestReport,
    out_dir: Path,
    *,
    stem: str = "kotosub",
    write_markdown: bool = True,
) -> tuple[Path, Path | None]:
    """Write synchronized `<stem>.smoketest.report.json` and optional `.md` files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.smoketest.report.json"
    json_path.write_text(render_smoketest_json(report), encoding="utf-8")

    md_path: Path | None = None
    if write_markdown:
        md_path = out_dir / f"{stem}.smoketest.report.md"
        md_path.write_text(render_smoketest_markdown(report), encoding="utf-8")

    return json_path, md_path
