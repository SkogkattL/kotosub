"""Visual-width CJK/Latin line wrapping and ASS override escaping utilities."""

from __future__ import annotations

import unicodedata
from typing import Final

# Punctuation characters that should not start a wrapped continuation line
# (light Japanese/Chinese kinsoku shori + matching ASCII/ASS closing marks).
_KINSOKU_NO_START: Final[frozenset[str]] = frozenset(
    {
        "。",
        "、",
        "！",
        "？",
        "」",
        "』",
        "）",
        "】",
        "》",
        "〉",
        "〕",
        "｝",
        "，",
        "．",
        "：",
        "；",
        "・",
        "ー",
        "…",
        "～",
        "ぁ",
        "ぃ",
        "ぅ",
        "ぇ",
        "ぉ",
        "っ",
        "ゃ",
        "ゅ",
        "ょ",
        "ゎ",
        "ァ",
        "ィ",
        "ゥ",
        "ェ",
        "ォ",
        "ッ",
        "ャ",
        "ュ",
        "ョ",
        "ヮ",
        "!",
        "?",
        ",",
        ".",
        ":",
        ";",
        ")",
        "]",
        "}",
        r"\}",
    }
)


def char_visual_width(ch: str) -> int:
    """Return the visual cell width of a single Unicode character.

    - Zero-width combining marks (`unicodedata.combining(ch) > 0`): ``0``
    - East Asian Wide (`"W"`) or Fullwidth (`"F"`): ``2``
    - All other characters (Latin, digits, spaces, halfwidth/narrow/neutral/ambiguous): ``1``
    """
    if len(ch) != 1:
        raise ValueError(f"Expected a single character, got {ch!r}.")
    if unicodedata.combining(ch) > 0:
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def visual_width(text: str) -> int:
    """Return the total visual cell width of a single line of text."""
    return sum(char_visual_width(ch) for ch in text)


def escape_ass_text(text: str, *, convert_newlines: bool = False) -> str:
    """Escape ASS override braces (`{` / `}`) and normalize line endings.

    Normalizes CRLF/CR to LF and escapes ``{`` -> ``\\{`` and ``}`` -> ``\\}``
    without altering existing ``\\N`` line breaks. Pass ``convert_newlines=True``
    to also convert literal ``\\n`` line breaks to ASS ``\\N``.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    escaped = normalized.replace("{", r"\{").replace("}", r"\}")
    if convert_newlines:
        escaped = escaped.replace("\n", r"\N")
    return escaped


def _iter_atomic_clusters(text: str) -> list[str]:
    """Split text into indivisible visual/escape clusters.

    Keeps zero-width combining marks attached to their preceding base character
    and preserves ASS-escaped braces (``\\{`` and ``\\}``) as atomic pairs.
    """
    clusters: list[str] = []
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        if ch == "\\" and idx + 1 < length and text[idx + 1] in ("{", "}"):
            cluster = text[idx : idx + 2]
            idx += 2
        else:
            cluster = ch
            idx += 1
        while idx < length and unicodedata.combining(text[idx]) > 0:
            cluster += text[idx]
            idx += 1
        clusters.append(cluster)
    return clusters


def _tokenize_paragraph(paragraph: str) -> list[tuple[str, bool]]:
    """Tokenize a single line/paragraph into `(token, is_space)` pairs.

    - Whitespace runs become breakable space tokens.
    - Wide/fullwidth (CJK) characters and ASS escape braces become single-cluster tokens.
    - Contiguous narrow non-whitespace characters (Latin words, numbers, attached
      punctuation) stay grouped as word tokens so English breaks on spaces rather
      than mid-word.
    """
    clusters = _iter_atomic_clusters(paragraph)
    tokens: list[tuple[str, bool]] = []
    idx = 0
    total = len(clusters)

    while idx < total:
        cluster = clusters[idx]
        if cluster[0].isspace():
            buf = [cluster]
            idx += 1
            while idx < total and clusters[idx][0].isspace():
                buf.append(clusters[idx])
                idx += 1
            tokens.append(("".join(buf), True))
            continue

        if cluster in (r"\{", r"\}"):
            # Keep escaped braces attached to adjacent narrow word text if present,
            # or standalone when adjacent to CJK/spaces.
            if tokens and not tokens[-1][1] and _is_narrow_word_token(tokens[-1][0]):
                prev_text, _ = tokens.pop()
                word_buf = [prev_text, cluster]
            else:
                word_buf = [cluster]
            idx += 1
            while idx < total and _is_narrow_word_cluster(clusters[idx]):
                word_buf.append(clusters[idx])
                idx += 1
            tokens.append(("".join(word_buf), False))
            continue

        if visual_width(cluster) >= 2:
            tokens.append((cluster, False))
            idx += 1
            continue

        # Narrow non-whitespace character: collect contiguous narrow word/punctuation run.
        word_buf = [cluster]
        idx += 1
        while idx < total and _is_narrow_word_cluster(clusters[idx]):
            word_buf.append(clusters[idx])
            idx += 1
        tokens.append(("".join(word_buf), False))

    return tokens


def _is_narrow_word_cluster(cluster: str) -> bool:
    """Return True if a cluster belongs to a contiguous narrow/Latin word run."""
    if cluster[0].isspace():
        return False
    if cluster in (r"\{", r"\}"):
        return True
    return visual_width(cluster) < 2


def _is_narrow_word_token(token: str) -> bool:
    """Return True if a token represents a narrow/Latin word run."""
    if not token or token[0].isspace():
        return False
    first_cluster = _iter_atomic_clusters(token)[0]
    return _is_narrow_word_cluster(first_cluster)


def _hard_break_token(token: str, max_visual_width: int) -> list[str]:
    """Hard-break a single overlong token at atomic cluster boundaries."""
    clusters = _iter_atomic_clusters(token)
    pieces: list[str] = []
    current: list[str] = []
    current_width = 0

    for cluster in clusters:
        c_width = visual_width(cluster)
        if current and current_width + c_width > max_visual_width:
            pieces.append("".join(current))
            current = [cluster]
            current_width = c_width
        else:
            current.append(cluster)
            current_width += c_width

    if current:
        pieces.append("".join(current))
    return pieces


def _strip_trailing_spaces(tokens: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    end = len(tokens)
    while end > 0 and tokens[end - 1][1]:
        end -= 1
    return tokens[:end]


def _try_kinsoku_pull(
    current: list[tuple[str, bool]],
    next_token: str,
    next_width: int,
    max_visual_width: int,
) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]] | None:
    """Pull trailing breakable token(s) to the next line so `next_token` won't start a line.

    Returns ``(remaining_line_tokens, pulled_tokens)`` if a valid pull exists that
    leaves non-empty content on the current line and fits within ``max_visual_width``,
    otherwise ``None``.
    """
    trimmed = _strip_trailing_spaces(current)
    if len(trimmed) < 2:
        return None

    # Walk backwards over any trailing kinsoku no-start tokens plus one lead token.
    cut = len(trimmed) - 1
    while cut > 0 and trimmed[cut][0] in _KINSOKU_NO_START:
        cut -= 1

    # Do not pull a whitespace token or empty out the current line.
    if cut <= 0 or trimmed[cut][1]:
        return None

    remaining = _strip_trailing_spaces(trimmed[:cut])
    if not remaining:
        return None

    pulled = trimmed[cut:]
    pulled_width = sum(visual_width(tok) for tok, _ in pulled)
    if pulled_width + next_width > max_visual_width:
        return None

    return remaining, pulled


def _wrap_paragraph(paragraph: str, max_visual_width: int) -> list[str]:
    """Wrap a single paragraph without embedded newlines."""
    if not paragraph or visual_width(paragraph) <= max_visual_width:
        return [paragraph]

    tokens = _tokenize_paragraph(paragraph)
    lines: list[str] = []
    current: list[tuple[str, bool]] = []
    current_width = 0

    for tok_text, is_space in tokens:
        tok_width = visual_width(tok_text)

        if is_space:
            if not current:
                # Drop leading whitespace at wrapped continuation line starts.
                if not lines:
                    current.append((tok_text, True))
                    current_width += tok_width
                continue
            if current_width + tok_width <= max_visual_width:
                current.append((tok_text, True))
                current_width += tok_width
            else:
                lines.append("".join(t for t, _ in _strip_trailing_spaces(current)))
                current = []
                current_width = 0
            continue

        if current_width + tok_width <= max_visual_width:
            current.append((tok_text, False))
            current_width += tok_width
            continue

        # Token does not fit on the current line.
        if current:
            if tok_text in _KINSOKU_NO_START:
                pulled_result = _try_kinsoku_pull(current, tok_text, tok_width, max_visual_width)
                if pulled_result is not None:
                    remaining, pulled = pulled_result
                    lines.append("".join(t for t, _ in remaining))
                    current = [*pulled, (tok_text, False)]
                    current_width = sum(visual_width(t) for t, _ in current)
                    continue

            flushed = _strip_trailing_spaces(current)
            if flushed:
                lines.append("".join(t for t, _ in flushed))
            current = []
            current_width = 0

        if tok_width <= max_visual_width:
            current = [(tok_text, False)]
            current_width = tok_width
        else:
            # Single token alone exceeds max_visual_width: hard-break cleanly.
            pieces = _hard_break_token(tok_text, max_visual_width)
            for piece in pieces[:-1]:
                lines.append(piece)
            last_piece = pieces[-1]
            current = [(last_piece, False)]
            current_width = visual_width(last_piece)

    if current:
        flushed = _strip_trailing_spaces(current)
        if flushed:
            lines.append("".join(t for t, _ in flushed))

    return lines if lines else [""]


def wrap_text(text: str, max_visual_width: int, *, newline: str = "\n") -> str:
    """Wrap subtitle text to fit within ``max_visual_width`` visual cells per line.

    - Preserves explicit ``\\n`` paragraph breaks (normalizing CRLF/CR to LF).
    - Wraps space-delimited Latin/English text on whitespace boundaries, only
      hard-breaking a single word if its width alone exceeds ``max_visual_width``.
    - Wraps CJK (and mixed CJK/Latin) text at character/word boundaries with
      light kinsoku care so lines do not start with closing punctuation when
      avoidable.
    - Joins all resulting lines with ``newline`` (e.g. ``"\\n"`` or ``"\\N"``).
    """
    if max_visual_width <= 0:
        raise ValueError(f"max_visual_width must be > 0, got {max_visual_width}.")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = normalized.split("\n")
    wrapped_lines: list[str] = []
    for paragraph in paragraphs:
        wrapped_lines.extend(_wrap_paragraph(paragraph, max_visual_width))
    return newline.join(wrapped_lines)


def format_ass_wrapped(text: str, max_visual_width: int) -> str:
    """Escape ASS override braces and wrap text using ASS ``\\N`` line breaks."""
    return wrap_text(escape_ass_text(text), max_visual_width, newline=r"\N")
