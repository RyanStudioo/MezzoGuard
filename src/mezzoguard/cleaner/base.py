"""Platform-independent text cleaning and masking pipeline.

The pipeline is deliberately fixed and order-dependent:

1. NFKC Unicode normalization.
2. Removal of invisible format characters (keeping the emoji ZWJ where it joins
   two pictographs), lone surrogates, and non-whitespace control characters.
3. Whitespace collapse.
4. One single left-to-right masking pass over one combined alternation.

No final whitespace pass is needed: every replacement is a whitespace-free
token (or a verbatim match, which by pattern contains no whitespace), so the
collapsed whitespace from stage 3 survives masking unchanged.

Masking happens in one left-to-right pass over one combined alternation, so
emitted tokens are never re-scanned by a later rule. Link text is masked with
the same non-Markdown rules inside the Markdown rule's replacement, which keeps
mentions inside link text masked without a second pass over the message. Links
and emails are matched before platform mentions, which is what prevents
``https://x.com/@user`` and ``foo@bar.com`` from producing user-mention tokens.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping
from functools import lru_cache

from .rules.core import Replacement, Rule, RuleSet
from .rules.links import (
    AUTOLINK_PATTERN,
    BARE_URL_PATTERN,
    EMAIL_PATTERN,
    SHORTCODE_PATTERN,
    is_scheme_body_char,
    is_scheme_start_char,
    replace_bare_url,
    replace_email,
    replace_shortcode,
)
from .rules.markdown import MARKDOWN_LINK_PATTERN
from .rules.slurs import (
    SLUR_RULESET,
    SLUR_TIER_1_RULESET,
    SLUR_TIER_2_RULESET,
    SLUR_TIER_ORDER,
    SLUR_TIER_RULESET,
    SLUR_TIERS,
    slur_ruleset,
)
from .rules.tokens import (
    CHANNEL_TOKEN,
    EMOJI_TOKEN,
    LINK_TOKEN,
    MASS_PING_TOKEN,
    MAX_TEXT_LENGTH,
    SLUR_LOW_TOKEN,
    SLUR_SEVERE_TOKEN,
    SLUR_TOKEN,
    USER_MENTION_TOKEN,
)

# ---------------------------------------------------------------------------
# Stage 1-3 and 5 helpers: normalization and whitespace
# ---------------------------------------------------------------------------

_ZWJ = "\u200d"
_EXTRA_INVISIBLE = frozenset({"\u034f"})  # combining grapheme joiner (Mn, not Cf)
# Non-Cf blank/filler characters commonly used to split keywords/mentions.
_FILLER_CHARS = frozenset({"\u115f", "\u1160", "\u2800", "\u3164", "\uffa0"})
_KEYCAP_BASES = frozenset("#*0123456789")
_EMOJI_TAG_RANGE = (0xE0020, 0xE007F)
_BLACK_FLAG = 0x1F3F4
_BLACK_FLAG_CHAR = chr(_BLACK_FLAG)

# ASCII has no Cf/Cs/extra-invisible/combining characters, so a tiny prebuilt
# table handles the common case cheaply.
_ASCII_CONTROL_TABLE = {
    cp: None for cp in range(128) if unicodedata.category(chr(cp)) == "Cc" and not chr(cp).isspace()
}


def _collapse_whitespace(text: str, *, space_only: bool = False) -> str:
    """Collapse every whitespace run to one space and trim the result.

    With ``space_only`` the caller guarantees the only whitespace present is
    ASCII space (see ``TextCleaner.clean``), so three C-level scans can prove
    the text is already collapsed and return it without allocating the
    split/join lists.
    """
    if space_only and not text.startswith(" ") and not text.endswith(" ") and "  " not in text:
        return text
    return " ".join(text.split())


_EXTENDED_PICTOGRAPHIC_RANGES = (
    (0x00A9, 0x00A9),
    (0x00AE, 0x00AE),
    (0x203C, 0x203C),
    (0x2049, 0x2049),
    (0x2122, 0x2122),
    (0x2139, 0x2139),
    (0x2194, 0x2199),
    (0x21A9, 0x21AA),
    (0x231A, 0x231B),
    (0x2328, 0x2328),
    (0x23CF, 0x23CF),
    (0x23E9, 0x23F3),
    (0x23F8, 0x23FA),
    (0x24C2, 0x24C2),
    (0x25AA, 0x25AB),
    (0x25B6, 0x25B6),
    (0x25C0, 0x25C0),
    (0x25FB, 0x25FE),
    (0x2600, 0x2604),
    (0x260E, 0x260E),
    (0x2611, 0x2611),
    (0x2614, 0x2615),
    (0x2618, 0x2618),
    (0x261D, 0x261D),
    (0x2620, 0x2620),
    (0x2622, 0x2623),
    (0x2626, 0x2626),
    (0x262A, 0x262A),
    (0x262E, 0x262F),
    (0x2638, 0x263A),
    (0x2640, 0x2640),
    (0x2642, 0x2642),
    (0x2648, 0x2653),
    (0x265F, 0x2660),
    (0x2663, 0x2663),
    (0x2665, 0x2666),
    (0x2668, 0x2668),
    (0x267B, 0x267B),
    (0x267E, 0x267F),
    (0x2692, 0x2697),
    (0x2699, 0x2699),
    (0x269B, 0x269C),
    (0x26A0, 0x26A1),
    (0x26A7, 0x26A7),
    (0x26AA, 0x26AB),
    (0x26B0, 0x26B1),
    (0x26BD, 0x26BE),
    (0x26C4, 0x26C5),
    (0x26C8, 0x26C8),
    (0x26CE, 0x26CF),
    (0x26D1, 0x26D1),
    (0x26D3, 0x26D4),
    (0x26E9, 0x26EA),
    (0x26F0, 0x26F5),
    (0x26F7, 0x26FA),
    (0x26FD, 0x26FD),
    (0x2702, 0x2702),
    (0x2705, 0x2705),
    (0x2708, 0x270D),
    (0x270F, 0x270F),
    (0x2712, 0x2712),
    (0x2714, 0x2714),
    (0x2716, 0x2716),
    (0x271D, 0x271D),
    (0x2721, 0x2721),
    (0x2728, 0x2728),
    (0x2733, 0x2734),
    (0x2744, 0x2744),
    (0x2747, 0x2747),
    (0x274C, 0x274C),
    (0x274E, 0x274E),
    (0x2753, 0x2755),
    (0x2757, 0x2757),
    (0x2763, 0x2764),
    (0x2795, 0x2797),
    (0x27A1, 0x27A1),
    (0x27B0, 0x27B0),
    (0x27BF, 0x27BF),
    (0x2934, 0x2935),
    (0x2B05, 0x2B07),
    (0x2B1B, 0x2B1C),
    (0x2B50, 0x2B50),
    (0x2B55, 0x2B55),
    (0x3030, 0x3030),
    (0x303D, 0x303D),
    (0x3297, 0x3297),
    (0x3299, 0x3299),
    (0x1F004, 0x1F004),
    (0x1F02C, 0x1F02F),
    (0x1F094, 0x1F09F),
    (0x1F0AF, 0x1F0B0),
    (0x1F0C0, 0x1F0C0),
    (0x1F0CF, 0x1F0D0),
    (0x1F0F6, 0x1F0FF),
    (0x1F170, 0x1F171),
    (0x1F17E, 0x1F17F),
    (0x1F18E, 0x1F18E),
    (0x1F191, 0x1F19A),
    (0x1F1AE, 0x1F1E5),
    (0x1F201, 0x1F20F),
    (0x1F21A, 0x1F21A),
    (0x1F22F, 0x1F22F),
    (0x1F232, 0x1F23A),
    (0x1F23C, 0x1F23F),
    (0x1F249, 0x1F25F),
    (0x1F266, 0x1F321),
    (0x1F324, 0x1F393),
    (0x1F396, 0x1F397),
    (0x1F399, 0x1F39B),
    (0x1F39E, 0x1F3F0),
    (0x1F3F3, 0x1F3F5),
    (0x1F3F7, 0x1F3FA),
    (0x1F400, 0x1F4FD),
    (0x1F4FF, 0x1F53D),
    (0x1F549, 0x1F54E),
    (0x1F550, 0x1F567),
    (0x1F56F, 0x1F570),
    (0x1F573, 0x1F57A),
    (0x1F587, 0x1F587),
    (0x1F58A, 0x1F58D),
    (0x1F590, 0x1F590),
    (0x1F595, 0x1F596),
    (0x1F5A4, 0x1F5A5),
    (0x1F5A8, 0x1F5A8),
    (0x1F5B1, 0x1F5B2),
    (0x1F5BC, 0x1F5BC),
    (0x1F5C2, 0x1F5C4),
    (0x1F5D1, 0x1F5D3),
    (0x1F5DC, 0x1F5DE),
    (0x1F5E1, 0x1F5E1),
    (0x1F5E3, 0x1F5E3),
    (0x1F5E8, 0x1F5E8),
    (0x1F5EF, 0x1F5EF),
    (0x1F5F3, 0x1F5F3),
    (0x1F5FA, 0x1F64F),
    (0x1F680, 0x1F6C5),
    (0x1F6CB, 0x1F6D2),
    (0x1F6D5, 0x1F6E5),
    (0x1F6E9, 0x1F6E9),
    (0x1F6EB, 0x1F6F0),
    (0x1F6F3, 0x1F6FF),
    (0x1F7DA, 0x1F7FF),
    (0x1F80C, 0x1F80F),
    (0x1F848, 0x1F84F),
    (0x1F85A, 0x1F85F),
    (0x1F888, 0x1F88F),
    (0x1F8AE, 0x1F8AF),
    (0x1F8BC, 0x1F8BF),
    (0x1F8C2, 0x1F8CF),
    (0x1F8D9, 0x1F8FF),
    (0x1F90C, 0x1F93A),
    (0x1F93C, 0x1F945),
    (0x1F947, 0x1F9FF),
    (0x1FA58, 0x1FA5F),
    (0x1FA6E, 0x1FAFF),
    (0x1FC00, 0x1FFFD),
)
_EXTENDED_PICTOGRAPHIC = frozenset(
    codepoint for start, end in _EXTENDED_PICTOGRAPHIC_RANGES for codepoint in range(start, end + 1)
)


def _is_pictographic(char: str) -> bool:
    """Return whether ``char`` has the Unicode Extended_Pictographic property."""
    return ord(char) in _EXTENDED_PICTOGRAPHIC


def _is_emoji_extension(char: str) -> bool:
    """Characters that may sit between an emoji base and a following ZWJ."""
    codepoint = ord(char)
    return (
        codepoint in {0xFE0E, 0xFE0F}
        or 0xE0100 <= codepoint <= 0xE01EF  # variation selectors supplement
        or 0x1F3FB <= codepoint <= 0x1F3FF  # skin-tone modifiers
        or unicodedata.combining(char) != 0
        or unicodedata.category(char) in {"Mn", "Me", "Sk"}
    )


def _has_pictograph_before(chars: list[str]) -> bool:
    index = len(chars) - 1
    while index >= 0 and _is_emoji_extension(chars[index]):
        index -= 1
    return index >= 0 and _is_pictographic(chars[index])


def _is_removable_mark(char: str) -> bool:
    """Combining marks, variation selectors, and enclosing marks we sanitize."""
    category = unicodedata.category(char)
    return category in {"Mn", "Mc", "Me"} or unicodedata.combining(char) != 0


def _last_base_before_marks(chars: list[str]) -> str:
    index = len(chars) - 1
    while index >= 0 and _is_emoji_extension(chars[index]):
        index -= 1
    return chars[index] if index >= 0 else ""


def _keep_mark(char: str, next_char: str, output: list[str]) -> bool:
    """Keep only marks that are part of an emoji/keycap grapheme."""
    base = _last_base_before_marks(output)
    codepoint = ord(char)
    if char in {"\ufe0e", "\ufe0f"}:
        if next_char == "\u20e3":
            return base in _KEYCAP_BASES
        return _has_pictograph_before(output)
    if char == "\u20e3":
        return base in _KEYCAP_BASES
    if 0xE0100 <= codepoint <= 0xE01EF:
        return _has_pictograph_before(output)
    return False


def _next_visible_char(text: str, start: int) -> str:
    """Return the next character that survives sanitization after ``start``."""
    for char in text[start:]:
        category = unicodedata.category(char)
        if (
            char in _FILLER_CHARS
            or char in _EXTRA_INVISIBLE
            or category in {"Cf", "Cs", "Cn"}
            or (category == "Cc" and not char.isspace())
            or (_is_removable_mark(char) and char != "\u20e3")
        ):
            continue
        return char
    return ""


def _emoji_tag_sequence_end(text: str, index: int) -> int | None:
    """Return the index of the cancel tag for a valid tag sequence, if any."""
    probe = index + 1
    while probe < len(text):
        codepoint = ord(text[probe])
        if codepoint == _EMOJI_TAG_RANGE[1]:
            return probe if probe > index + 1 else None
        if not (_EMOJI_TAG_RANGE[0] <= codepoint < _EMOJI_TAG_RANGE[1]):
            return None
        probe += 1
    return None


def _sanitize_characters_slow(text: str) -> str:
    """Remove invisibles, controls, fillers, and non-emoji combining marks.

    Every ``Cf`` character is removed except:

    * a ZWJ that joins two pictographs, so family/role emoji survive; and
    * tag characters inside an emoji tag sequence (subdivision flags), which are
      part of the grapheme even though they are technically format characters.

    Lone surrogates (``Cs``) and unassigned code points (``Cn``) are dropped so
    the result is always encodable as UTF-8 and unassigned characters cannot
    smuggle invisible separators into words. Non-whitespace control characters
    (``Cc``, e.g. NUL, ESC, DEL, and
    C1 controls) are also dropped; whitespace controls (tab, newline, ...) are
    kept so the following whitespace collapse turns them into a single space.
    Combining marks and variation selectors are dropped unless they belong to an
    emoji or keycap sequence, and non-``Cf`` filler characters are dropped too.
    """
    length = len(text)
    next_visible = [""] * (length + 1)
    next_char = ""
    for probe in range(length - 1, -1, -1):
        probe_char = text[probe]
        category = unicodedata.category(probe_char)
        if (
            probe_char in _FILLER_CHARS
            or probe_char in _EXTRA_INVISIBLE
            or category in {"Cf", "Cs", "Cn"}
            or (category == "Cc" and not probe_char.isspace())
            or (_is_removable_mark(probe_char) and probe_char != "\u20e3")
        ):
            next_visible[probe] = next_char
        else:
            next_char = probe_char
            next_visible[probe] = next_char

    output: list[str] = []
    index = 0
    while index < length:
        char = text[index]
        codepoint = ord(char)
        category = unicodedata.category(char)

        if char == _ZWJ:
            next_char = next_visible[index + 1]
            if next_char and _has_pictograph_before(output) and _is_pictographic(next_char):
                output.append(char)
            index += 1
            continue

        if codepoint == _BLACK_FLAG:
            tag_end = _emoji_tag_sequence_end(text, index)
            if tag_end is not None:
                output.append(char)
                output.extend(text[index + 1 : tag_end + 1])
                index = tag_end + 1
                continue

        if _EMOJI_TAG_RANGE[0] <= codepoint <= _EMOJI_TAG_RANGE[1]:
            index += 1
            continue

        if category in {"Cs", "Cn"} or (category == "Cc" and not char.isspace()):
            index += 1
            continue

        if category == "Cf" or char in _EXTRA_INVISIBLE or char in _FILLER_CHARS:
            index += 1
            continue

        if _is_removable_mark(char):
            next_char = next_visible[index + 1]
            if not _keep_mark(char, next_char, output):
                index += 1
                continue

        output.append(char)
        index += 1

    return "".join(output)


def _sanitize_characters(text: str) -> str:
    """Sanitize characters (fast path for ASCII-only input)."""
    if text.isascii():
        return text if text.isprintable() else text.translate(_ASCII_CONTROL_TABLE)
    return _sanitize_characters_slow(text)


def _sanitize_characters_prechecked(text: str, printable_ok: bool) -> str:
    if text.isascii():
        if printable_ok:
            return text
        return text.translate(_ASCII_CONTROL_TABLE)
    return _sanitize_characters_slow(text)


@lru_cache(maxsize=512)
def _compile_alternation(rule_specs: tuple[tuple[str, str], ...]) -> re.Pattern[str]:
    """Compile one alternation with one named group per rule.

    Cached per rule layout, which is what makes repeated cleaner construction
    (including one cleaner per supported platform) cheap.

    Rules sharing a ``_RULE_GROUPS`` prefix (all Discord angle markup starts
    with ``<``, the ``@`` rules share a lookbehind + ``@``, …) are factored
    into a single top-level branch with the shared prefix outside the named
    groups: the engine then tests that prefix once per position instead of
    once per rule. The factored branch sits at the position of its first
    selected member, with members in their original relative order, and the
    group first-characters are disjoint from every other branch start, so
    leftmost-match semantics are unchanged. A group with a single selected
    member (or a pattern that does not start with the shared prefix) falls
    back to a standalone branch.
    """
    groups: dict[str, list[tuple[str, str]]] = {}
    for name, pattern in rule_specs:
        group = _RULE_GROUPS.get(name)
        if group is None:
            continue
        _, prefix = group
        if pattern.startswith(prefix):
            groups.setdefault(group[0], []).append((name, pattern[len(prefix) :]))

    parts: list[str] = []
    emitted: set[str] = set()
    for name, pattern in rule_specs:
        group = _RULE_GROUPS.get(name)
        if group is not None:
            key, prefix = group
            members = groups.get(key)
            if members is not None and len(members) >= 2:
                if key in emitted:
                    continue
                emitted.add(key)
                inner = "|".join(f"(?P<{member}>{body})" for member, body in members)
                parts.append(f"{prefix}(?:{inner})")
                continue
        parts.append(f"(?P<{name}>{pattern})")
    # Masking rules are matched case-insensitively (including Unicode case
    # equivalents such as İ/ı), matching the original combined alternation.
    return re.compile("|".join(parts), re.IGNORECASE | re.UNICODE)


# Each rule has a necessary trigger: if none of the required trigger
# characters/substrings are present, the rule cannot match and is left out of
# the alternation for that text. Unknown/custom rule names are always active.
_TRIGGER_AT = 1 << 0
_TRIGGER_LT = 1 << 1
_TRIGGER_COLON = 1 << 2
_TRIGGER_MD_LINK = 1 << 3
_TRIGGER_URL = 1 << 4
_TRIGGER_REDDIT = 1 << 5
_TRIGGER_DISCORD_INVITE = 1 << 6

_RULE_TRIGGERS: dict[str, int] = {
    "markdown_link": _TRIGGER_MD_LINK,
    "autolink": _TRIGGER_LT,
    "bare_url": _TRIGGER_URL,
    "email": _TRIGGER_AT,
    "discord_mass_ping": _TRIGGER_AT,
    "discord_role": _TRIGGER_AT | _TRIGGER_LT,
    "discord_user": _TRIGGER_AT | _TRIGGER_LT,
    "discord_channel": _TRIGGER_LT,
    "discord_custom_emoji": _TRIGGER_LT,
    "discord_invite": _TRIGGER_DISCORD_INVITE,
    "discord_protected_markup": _TRIGGER_LT,
    "reddit_user": _TRIGGER_REDDIT,
    "reddit_subreddit": _TRIGGER_REDDIT,
    "twitter_handle": _TRIGGER_AT,
    "shortcode": _TRIGGER_COLON,
}

# Look-alike bracket/slash characters accepted alongside the ASCII forms.
# CJK and mathematical angle brackets for Discord markup, and fraction/division
# slashes for Reddit references.
_ANGLE_LEFT_CHARS = "<\u3008\u27e8"
_ANGLE_RIGHT_CHARS = ">\u3009\u27e9"
_REDDIT_SLASH_CHARS = "/\u2044\u2215\u29f8"
# Middle/ideographic/katakana dots and math dots accepted in place of ".".
_DOT_LOOKALIKE_CHARS = "\u00b7\u2022\u2027\u2219\u22c5\u3002\u30fb\uff65"

# Shared prefixes for the factored platform rule groups.
_AT_RULE_PREFIX = r"(?<![^\W_])(?<!@)@"
_REDDIT_RULE_PREFIX = rf"(?<![^\W_])(?<![{_REDDIT_SLASH_CHARS}])[{_REDDIT_SLASH_CHARS}]?"

# Rules grouped by a shared pattern prefix: ``(group key, shared prefix)``.
# See :func:`_compile_alternation`. Every member's trigger in ``_RULE_TRIGGERS``
# already includes the group's trigger, so a group is only ever selected when
# its prefix can match.
_RULE_GROUPS: dict[str, tuple[str, str]] = {
    "autolink": ("angle", "<"),
    "discord_role": ("angle", "<"),
    "discord_user": ("angle", "<"),
    "discord_channel": ("angle", "<"),
    "discord_custom_emoji": ("angle", "<"),
    "discord_protected_markup": ("angle", "<"),
    "discord_mass_ping": ("at", _AT_RULE_PREFIX),
    "twitter_handle": ("at", _AT_RULE_PREFIX),
    "reddit_user": ("reddit", _REDDIT_RULE_PREFIX),
    "reddit_subreddit": ("reddit", _REDDIT_RULE_PREFIX),
}

# Only the concrete built-in cleaners use the candidate scanner; a subclass
# that adds or changes rules falls back to the full-pattern scan.
_CANDIDATE_SCAN_CLEANER_TYPES: list[type] = []

# Below this length a single combined-regex scan is faster than locating
# candidate starts first.
_CANDIDATE_SCAN_MIN_LENGTH = 256


def _append_find_all(text: str, needle: str, out: list[int]) -> None:
    start = 0
    while True:
        index = text.find(needle, start)
        if index < 0:
            return
        out.append(index)
        start = index + 1


def _is_email_local_char(char: str) -> bool:
    return char.isalnum() or char in "_%+-.'"


def _email_candidate_starts(text: str, at_positions: list[int]) -> list[int]:
    """Positions that can start an email match ending at one of ``at_positions``."""
    starts: list[int] = []
    for at in at_positions:
        if at == 0:
            continue
        if text[at - 1] == '"':
            # Quoted local part: find the matching unescaped opening quote.
            index = at - 2
            while index >= 0:
                if text[index] == '"':
                    backslashes = 0
                    probe = index - 1
                    while probe >= 0 and text[probe] == "\\":
                        backslashes += 1
                        probe -= 1
                    if backslashes % 2 == 0:
                        starts.append(index)
                        break
                index -= 1
        index = at - 1
        if index < 0 or not _is_email_local_char(text[index]):
            continue
        run_start = index
        index -= 1
        while index >= 0 and _is_email_local_char(text[index]):
            run_start = index
            index -= 1
        for start in range(run_start, at):
            if start == 0:
                starts.append(start)
                continue
            previous = text[start - 1]
            if not (previous.isalnum() or previous in "@#"):
                starts.append(start)
    return starts


def _append_colon_scheme_starts(lower: str, positions: list[int]) -> None:
    """Add every possible start of a colon or ``scheme://`` pattern.

    ``re.finditer`` returns only the leftmost non-overlapping scheme-like run
    (for example ``com`` in ``com-ws://``), which misses later valid starts
    (``ws://``) after an earlier match consumes the prefix. Walking back from
    each colon and recording every letter start is a safe superset.
    """
    start = 0
    while True:
        colon = lower.find(":", start)
        if colon < 0:
            return
        probe = colon - 1
        while probe >= 0 and is_scheme_body_char(lower[probe]):
            if is_scheme_start_char(lower[probe]):
                positions.append(probe)
            probe -= 1
        start = colon + 1


def _candidate_positions(text: str, flags: int) -> list[int] | None:
    """Return sorted positions where any built-in masking rule can start.

    This is a superset of every possible match start for the enabled rules,
    so anchored ``pattern.match(text, pos)`` calls in order reproduce the
    combined-pattern leftmost-first scan exactly. ``None`` means the fast
    lowercase scan is unavailable and the caller should use ``pattern.sub``.
    """
    positions: list[int] = []
    at_positions: list[int] = []
    if flags & _TRIGGER_MD_LINK:
        # Markdown links start at "!" only when immediately followed by "[";
        # adding the preceding "!" from each "[" avoids a separate scan.
        start = 0
        while True:
            index = text.find("[", start)
            if index < 0:
                break
            positions.append(index)
            if index > 0 and text[index - 1] == "!":
                positions.append(index - 1)
            start = index + 1
    if flags & _TRIGGER_LT:
        for bracket in _ANGLE_LEFT_CHARS:
            _append_find_all(text, bracket, positions)
    if flags & _TRIGGER_AT:
        start = 0
        while True:
            index = text.find("@", start)
            if index < 0:
                break
            positions.append(index)
            at_positions.append(index)
            start = index + 1
        # Quoted email local parts can start at any quote, including a quote
        # escaped by a backslash inside another quoted local part.
        start = 0
        while True:
            index = text.find('"', start)
            if index < 0:
                break
            positions.append(index)
            start = index + 1
    if flags & _TRIGGER_COLON:
        _append_find_all(text, ":", positions)
    if flags & _TRIGGER_DISCORD_INVITE:
        for invite_match in re.finditer(r"discord\.gg", text, re.IGNORECASE):
            positions.append(invite_match.start())

    if flags & (_TRIGGER_URL | _TRIGGER_REDDIT):
        lower = text.lower()
        # The only codepoint whose lowercase mapping changes length is U+0130;
        # with equal lengths every position maps one-to-one.
        if len(lower) != len(text):
            return None
        if flags & _TRIGGER_URL:
            _append_find_all(lower, "www.", positions)
            # Explicit scheme forms (including look-alike letters) can start at
            # any word preceding a colon, not only the leftmost non-overlapping
            # regex match.
            _append_colon_scheme_starts(lower, positions)
        if flags & _TRIGGER_REDDIT:
            for letter in "ur":
                for slash in _REDDIT_SLASH_CHARS:
                    prefix = letter + slash
                    start = 0
                    while True:
                        index = lower.find(prefix, start)
                        if index < 0:
                            break
                        positions.append(index)
                        if index > 0 and text[index - 1] in _REDDIT_SLASH_CHARS:
                            positions.append(index - 1)
                        start = index + 1

    if at_positions:
        positions.extend(_email_candidate_starts(text, at_positions))
    positions.sort()
    return positions


def _trigger_flags(text: str) -> int:
    flags = 0
    if "@" in text:
        flags |= _TRIGGER_AT
    if any(char in text for char in _ANGLE_LEFT_CHARS):
        flags |= _TRIGGER_LT
    if ":" in text:
        flags |= _TRIGGER_COLON
    if "](" in text:
        flags |= _TRIGGER_MD_LINK
    lower = text.lower()
    if "www." in lower or ":" in text:
        flags |= _TRIGGER_URL
    if re.search(r"discord\.gg", text, re.IGNORECASE):
        flags |= _TRIGGER_DISCORD_INVITE
    if any(char in text for char in _REDDIT_SLASH_CHARS) and any(
        f"{letter}{slash}" in lower for letter in "ur" for slash in _REDDIT_SLASH_CHARS
    ):
        flags |= _TRIGGER_REDDIT
    return flags


def _boundary_splits_grapheme(text: str, cut: int) -> bool:
    """Return whether ``cut`` falls inside a combining/emoji grapheme cluster."""
    if cut <= 0 or cut >= len(text):
        return False
    previous = text[cut - 1]
    following = text[cut]
    if previous == _ZWJ or following == _ZWJ:
        return True
    if _is_emoji_extension(following) or _is_removable_mark(following):
        return True
    if 0x1F1E6 <= ord(previous) <= 0x1F1FF and 0x1F1E6 <= ord(following) <= 0x1F1FF:
        count = 0
        index = cut - 1
        while index >= 0 and 0x1F1E6 <= ord(text[index]) <= 0x1F1FF:
            count += 1
            index -= 1
        return count % 2 == 1
    return 0xE0020 <= ord(following) <= 0xE007F and (
        previous == _BLACK_FLAG_CHAR or 0xE0020 <= ord(previous) <= 0xE007F
    )


def _grapheme_start(text: str, cut: int) -> int:
    """Move ``cut`` back to the start of the grapheme cluster crossing it."""
    start = cut
    while start > 0:
        previous = text[start - 1]
        following = text[start] if start < len(text) else ""
        if previous == _ZWJ:
            start -= 1
            while start > 0 and _is_emoji_extension(text[start - 1]):
                start -= 1
            if start > 0:
                start -= 1
            continue
        if following == _ZWJ:
            start -= 1
            while start > 0 and _is_emoji_extension(text[start - 1]):
                start -= 1
            continue
        if following and (_is_emoji_extension(following) or _is_removable_mark(following)):
            start -= 1
            continue
        if 0x1F1E6 <= ord(previous) <= 0x1F1FF and following and 0x1F1E6 <= ord(following) <= 0x1F1FF:
            while start > 0 and 0x1F1E6 <= ord(text[start - 1]) <= 0x1F1FF:
                start -= 1
            continue
        if (
            0xE0020 <= ord(previous) <= 0xE007F
            or previous == _BLACK_FLAG_CHAR
            or (following and 0xE0020 <= ord(following) <= 0xE007F)
        ):
            start -= 1
            while start > 0 and (0xE0020 <= ord(text[start - 1]) <= 0xE007F or text[start - 1] == _BLACK_FLAG_CHAR):
                start -= 1
            continue
        break
    return start


_DELIMITER_CHARS = frozenset("*_~`|")
_URL_SCHEME_BACKOFF_RE = re.compile(
    r"(?i)(?:https?|hxxps?|ftp|mailto|javascript|data|vbscript):(?://)?"
    r"|www\."
    r"|[^\W\d_](?:[^\W_]|[+.\-])*(?<!https)(?<!http)(?<!hxxps)(?<!hxxp)(?<!ftp)://"
)
_CAP_ANGLE_LEFT = _ANGLE_LEFT_CHARS + "\uff1c"
_CAP_ANGLE_RIGHT = _ANGLE_RIGHT_CHARS + "\uff1e"
_CAP_INVITE_RE = re.compile(r"(?i)discord\.gg(?:/[^\s<>()\[\]{}]*)?")


def _is_shortcode_name_char(char: str) -> bool:
    return char.isalnum() or char in "_.+-"


def _rfind_colon(text: str, end: int) -> int:
    return max(text.rfind(":", 0, end), text.rfind("\uff1a", 0, end))


def _shortcode_chain_start(text: str, colon: int) -> int:
    """Walk back to the opening colon of a colon-shared shortcode chain."""
    start = colon
    while start > 0:
        previous = _rfind_colon(text, start)
        if previous == -1:
            return start
        between = text[previous + 1 : start]
        if between and all(_is_shortcode_name_char(char) for char in between):
            start = previous
        else:
            return start
    return start


def _partial_email_at_cut(text: str, cut: int) -> int | None:
    """Return the ``@`` index of an email split at ``cut``, if any."""
    at = max(text.rfind("@", 0, cut), text.rfind("\uff20", 0, cut))
    if at <= 0:
        return None
    local_end = text[at - 1]
    if local_end.isspace() or local_end in "@<>":
        return None
    tail = text[at + 1 : cut]
    if any(char in "@<>\n\r" for char in tail):
        return None
    if not all(
        char.isalnum() or char in "._-[]:() \u00b7\u2022\u2027\u2219\u22c5\u3002\u30fb\uff65&#;" for char in tail
    ):
        return None
    if cut >= len(text):
        return None
    following = text[cut]
    if not following.isspace() and (
        following.isalnum() or following in "._-[]:()\u00b7\u2022\u2027\u2219\u22c5\u3002\u30fb\uff65&#;\uff20@"
    ):
        return at
    if following.isspace() and (not tail or not tail[-1].isalnum()):
        return at
    return None


def _backoff_url_scheme(text: str, cut: int) -> int:
    """Back off ``cut`` so it does not split a URL scheme still in progress."""
    if cut >= len(text):
        return cut
    window_start = max(0, cut - 512)
    window_end = min(len(text), cut + 512)
    window = text[window_start:window_end]
    best = cut
    for match in _URL_SCHEME_BACKOFF_RE.finditer(window):
        start = window_start + match.start()
        end = window_start + match.end()
        if start >= cut:
            break
        if end < cut:
            continue
        if any(char.isspace() for char in text[start:cut]):
            continue
        if start == window_start and window_start > 0:
            probe = start - 1
            while probe >= 0 and (text[probe].isalnum() or text[probe] in "+.-"):
                probe -= 1
            start = probe + 1
        best = min(best, start)
    return best


def _partial_at_token_start(text: str, cut: int) -> int | None:
    """Return the ``@`` index of a handle/mass-ping token split at ``cut``."""
    if cut <= 0 or cut >= len(text):
        return None
    following = text[cut]
    if not (following.isalnum() or following in "_@"):
        return None
    index = cut
    while index > 0 and (text[index - 1].isalnum() or text[index - 1] in "_@"):
        index -= 1
    for position in range(index, cut):
        if text[position] != "@":
            continue
        previous = text[position - 1] if position > 0 else ""
        if previous and (previous.isalnum() or previous == "@"):
            continue
        return position
    return None


def _partial_reddit_start(text: str, cut: int) -> int | None:
    """Return the start of a Reddit ``u/``/``r/`` reference split at ``cut``."""

    def _is_name_char(char: str) -> bool:
        return char.isalnum() or char in "_-"

    def _reference_start(letter_position: int) -> int | None:
        start = letter_position
        if start > 0 and text[start - 1] in _REDDIT_SLASH_CHARS:
            before = text[start - 2] if start >= 2 else ""
            if not before or (not before.isalnum() and before not in _REDDIT_SLASH_CHARS):
                start -= 1
        if start > 0 and (text[start - 1].isalnum() or text[start - 1] in _REDDIT_SLASH_CHARS):
            return None
        return start

    if cut <= 0 or cut >= len(text):
        return None
    following = text[cut]
    if not (_is_name_char(following) or following in _REDDIT_SLASH_CHARS):
        return None
    if following in "uUrR" and text[cut - 1] in _REDDIT_SLASH_CHARS:
        slash_position = cut - 1
        previous = text[slash_position - 1] if slash_position > 0 else ""
        if not previous or (not previous.isalnum() and previous not in _REDDIT_SLASH_CHARS):
            return slash_position
    if following in _REDDIT_SLASH_CHARS and text[cut - 1] in "uUrR":
        return _reference_start(cut - 1)
    index = cut
    while index > 0 and _is_name_char(text[index - 1]):
        index -= 1
    if index > 0 and text[index - 1] in _REDDIT_SLASH_CHARS:
        slash_position = index - 1
        if slash_position > 0 and text[slash_position - 1] in "uUrR":
            return _reference_start(slash_position - 1)
    return None


def _backoff_invite_prefix(text: str, cut: int) -> int:
    """Back off ``cut`` if it falls inside a Discord invite reference."""
    window_start = max(0, cut - 128)
    window_end = min(len(text), cut + 512)
    window = text[window_start:window_end]
    best = cut
    for match in _CAP_INVITE_RE.finditer(window):
        start = window_start + match.start()
        end = window_start + match.end()
        if start >= cut:
            break
        if end > cut:
            best = min(best, start)
    return best


def _safe_input_prefix(text: str, cap: int) -> str:
    """Cap ``text`` without leaving a half-cut token/markup/emoji at the end."""
    if len(text) <= cap:
        return text
    # Detect markup on an NFKC-folded view when lengths align one-to-one, so
    # fullwidth punctuation (``＜@123＞``, ``＠everyone``, ``：blobcat：``) is
    # backed off just like its ASCII equivalent. Slice the original text.
    normalized = unicodedata.normalize("NFKC", text)
    check = normalized if len(normalized) == len(text) else text
    cut = cap
    # Do not leave half of an angle construct or partial mass ping/handle/email.
    last_lt = max(check.rfind(bracket, 0, cut) for bracket in _CAP_ANGLE_LEFT)
    if last_lt != -1 and not any(char in _CAP_ANGLE_RIGHT for char in check[last_lt:cut]):
        gt_positions = [check.find(bracket, cut) for bracket in _CAP_ANGLE_RIGHT]
        gt_positions = [position for position in gt_positions if position != -1]
        next_gt = min(gt_positions) if gt_positions else -1
        if next_gt != -1 or not any(char.isspace() for char in check[last_lt:cut]):
            cut = min(cut, last_lt)
    last_colon = _rfind_colon(check, cut)
    if last_colon != -1:
        tail = check[last_colon + 1 : cut]
        if not any(char.isspace() or char in ":\uff1a" for char in tail) and all(
            _is_shortcode_name_char(char) for char in tail
        ):
            probe = cut
            while probe < len(check) and _is_shortcode_name_char(check[probe]):
                probe += 1
            if probe < len(check) and check[probe] in ":\uff1a":
                cut = min(cut, _shortcode_chain_start(check, last_colon))
    email_at = _partial_email_at_cut(check, cut)
    if email_at is not None:
        cut = min(cut, email_at)
    at_token = _partial_at_token_start(check, cut)
    if at_token is not None:
        cut = min(cut, at_token)
    reddit_start = _partial_reddit_start(check, cut)
    if reddit_start is not None:
        cut = min(cut, reddit_start)
    # Do not leave half of a Markdown delimiter run dangling at the cap.
    if cut < len(check) and not check[cut].isspace():
        start = cut
        while start > 0 and check[start - 1] in _DELIMITER_CHARS:
            start -= 1
        if start < cut:
            cut = min(cut, start)
    cut = _backoff_invite_prefix(check, cut)
    cut = _backoff_url_scheme(check, cut)
    if _boundary_splits_grapheme(text, cut):
        cut = _grapheme_start(text, cut)
    return text[:cut]


def _is_token_boundary(text: str, cut: int, tokens: tuple[str, ...]) -> bool:
    return any(token and (text.startswith(token, cut) or text[:cut].endswith(token)) for token in tokens)


def _emitted_token_spans(text: str, tokens: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    """Return merged spans of emitted tokens so later passes treat them as opaque."""
    spans: list[tuple[int, int]] = []
    for token in tokens:
        if not token:
            continue
        start = text.find(token)
        while start != -1:
            spans.append((start, start + len(token)))
            start = text.find(token, start + len(token))
    if not spans:
        return ()
    spans.sort()
    merged = [spans[0]]
    for start, end in spans[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            if end > previous_end:
                merged[-1] = (previous_start, end)
        else:
            merged.append((start, end))
    return tuple(merged)


def _spans_overlap(protected: tuple[tuple[int, int], ...], starts: tuple[int, ...], start: int, end: int) -> bool:
    index = bisect_left(starts, end) - 1
    return index >= 0 and protected[index][1] > start


_PROTECTED_TOKENS = (
    LINK_TOKEN,
    USER_MENTION_TOKEN,
    MASS_PING_TOKEN,
    CHANNEL_TOKEN,
    EMOJI_TOKEN,
    SLUR_TOKEN,
    SLUR_LOW_TOKEN,
    SLUR_SEVERE_TOKEN,
)


def _truncate_output(text: str, cap: int, extra_tokens: tuple[str, ...] = ()) -> str:
    """Cap output without splitting an emitted token, emoji, or delimiter run."""
    if len(text) <= cap:
        return text
    cut = cap
    tokens = tuple(
        dict.fromkeys(
            token
            for token in (
                LINK_TOKEN,
                USER_MENTION_TOKEN,
                MASS_PING_TOKEN,
                CHANNEL_TOKEN,
                EMOJI_TOKEN,
                SLUR_TOKEN,
                *extra_tokens,
            )
            if token
        )
    )
    # The look-back window must cover the longest token (custom ruleset tokens
    # can exceed the built-in lengths) or a token crossing the cut could start
    # before the window and be split.
    window = max((len(token) for token in tokens), default=16)
    while cut > 0:
        moved = False
        window_start = max(0, cut - window)
        for token in tokens:
            index = text.find(token, window_start)
            while index != -1 and index < cut:
                if index + len(token) > cut:
                    if index != cut:
                        cut = index
                        moved = True
                    break
                index = text.find(token, index + 1)
            if moved:
                break
        if moved:
            continue
        if _boundary_splits_grapheme(text, cut):
            new_cut = _grapheme_start(text, cut)
            if new_cut < cut:
                cut = new_cut
                moved = True
        if moved:
            continue
        if (
            0 < cut < len(text)
            and not text[cut].isspace()
            and text[cut - 1] in _DELIMITER_CHARS
            and not _is_token_boundary(text, cut, tokens)
        ):
            delimiter = text[cut - 1]
            start = cut
            while start > 0 and text[start - 1] == delimiter:
                start -= 1
            if start < cut:
                cut = start
                moved = True
        if not moved:
            break
    return text[:cut].rstrip()


def _build_dispatch_entries(rules: list[Rule]) -> dict[str, tuple[int, str | Callable[[re.Match[str]], str]]]:
    entries: dict[str, tuple[int, str | Callable[[re.Match[str]], str]]] = {}
    for rule in rules:
        replacement = rule.replacement
        if callable(replacement):
            entry: tuple[int, str | Callable[[re.Match[str]], str]] = (2, replacement)
        elif "\\" in replacement:
            entry = (1, replacement)
        else:
            entry = (0, replacement)
        entries[rule.name] = entry
    markdown_entry = entries.get("markdown_link")
    if markdown_entry is not None:
        # The Markdown pattern has inner named groups; lastgroup can point at
        # one of them instead of the outer markdown_link group.
        entries["md_prefix"] = markdown_entry
        entries["md_text"] = markdown_entry
    return entries


class TextCleaner:
    """Clean and mask text with the fixed platform-independent rules.

    Use :class:`~mezzoguard.cleaner.platforms.DiscordCleaner`,
    :class:`~mezzoguard.cleaner.platforms.RedditCleaner`, or
    :class:`~mezzoguard.cleaner.platforms.TwitterCleaner` to add a platform
    rule block. The base class itself is usable and masks links, emails, and
    unknown emoji shortcodes but no mentions.

    ``ruleset`` is a token-keyed :class:`RuleSet` stored on the object and used
    by :meth:`violates` / :meth:`violation_names`; it defaults to
    :data:`SLUR_RULESET`. ``mask_ruleset=True`` applies that ruleset during
    :meth:`clean`, replacing matches with each rule key. ``mask_slurs=True``
    applies the built-in :data:`SLUR_RULESET` during :meth:`clean`; both
    default to ``False`` and are independent, so custom rulesets do not change
    ``clean()`` unless ``mask_ruleset=True`` is passed. For severity-tiered
    masking, pass :data:`SLUR_TIER_RULESET` (or :data:`SLUR_TIERS` / the
    individual tier rulesets) with ``mask_ruleset=True``.
    """

    platform = "generic"

    def __init__(
        self,
        mask_slurs: bool = False,
        ruleset: RuleSet | Mapping[str, str | re.Pattern[str] | Iterable[str | re.Pattern[str]]] | None = None,
        mask_ruleset: bool = False,
    ) -> None:
        self.mask_slurs = bool(mask_slurs)
        self.mask_ruleset = bool(mask_ruleset)
        if ruleset is None:
            self.ruleset = SLUR_RULESET
        elif isinstance(ruleset, RuleSet):
            self.ruleset = ruleset
        elif isinstance(ruleset, Mapping):
            self.ruleset = RuleSet(ruleset)
        else:
            raise TypeError("ruleset must be a RuleSet, mapping, or None")
        self._candidate_scan = type(self) in _CANDIDATE_SCAN_CLEANER_TYPES
        rules = self._rules()
        self._replacements: dict[str, Replacement] = {rule.name: rule.replacement for rule in rules}
        self._dispatch_entries = _build_dispatch_entries(rules)
        self._dispatch_match = self._dispatch
        self._main_rule_specs = tuple((_RULE_TRIGGERS.get(rule.name), (rule.name, rule.pattern)) for rule in rules)
        self._main_patterns: dict[int, re.Pattern[str] | None] = {}

        text_rules = self._text_rules()
        self._text_rule_specs = tuple((_RULE_TRIGGERS.get(rule.name), (rule.name, rule.pattern)) for rule in text_rules)
        self._text_patterns: dict[int, re.Pattern[str] | None] = {}

    def _base_rules(self, *, include_markdown: bool = True) -> list[Rule]:
        rules = []
        if include_markdown:
            rules.append(Rule("markdown_link", MARKDOWN_LINK_PATTERN, self._replace_markdown))
        rules.extend(
            [
                Rule("autolink", AUTOLINK_PATTERN, LINK_TOKEN),
                Rule("bare_url", BARE_URL_PATTERN, replace_bare_url),
                # Email addresses always collapse to the same link token as URLs,
                # except when a scheme name was fused into the TLD (the callback
                # re-emits that scheme so the next pass can mask it).
                Rule("email", EMAIL_PATTERN, replace_email),
            ]
        )
        return rules

    def _platform_rules(self) -> list[Rule]:
        return []

    def _platform_and_shortcode_rules(self) -> list[Rule]:
        rules = self._platform_rules()
        # The shortcode rule is last: the Discord custom-emoji rule must see
        # "<:name:id>" before ":name:" can match inside it.
        rules.append(Rule("shortcode", SHORTCODE_PATTERN, replace_shortcode))
        return rules

    def _rules(self) -> list[Rule]:
        return self._base_rules() + self._platform_and_shortcode_rules()

    def _text_rules(self) -> list[Rule]:
        return self._base_rules(include_markdown=False) + self._platform_and_shortcode_rules()

    @staticmethod
    def _pattern_for_flags(
        specs: tuple[tuple[int | None, tuple[str, str]], ...],
        cache: dict[int, re.Pattern[str] | None],
        flags: int,
    ) -> re.Pattern[str] | None:
        try:
            return cache[flags]
        except KeyError:
            pass
        selected = tuple(spec for required, spec in specs if required is None or (flags & required) == required)
        pattern = _compile_alternation(selected) if selected else None
        cache[flags] = pattern
        return pattern

    @staticmethod
    def _pattern_for(
        specs: tuple[tuple[int | None, tuple[str, str]], ...],
        cache: dict[int, re.Pattern[str] | None],
        text: str,
    ) -> re.Pattern[str] | None:
        return TextCleaner._pattern_for_flags(specs, cache, _trigger_flags(text))

    def _replace_markdown(self, match: re.Match[str]) -> str:
        prefix = match.group("md_prefix")
        text = match.group("md_text")
        pattern = self._pattern_for(self._text_rule_specs, self._text_patterns, text)
        if pattern is not None:
            text = pattern.sub(self._dispatch_match, text)
        return f"{prefix}{text}]({LINK_TOKEN})"

    def _dispatch(self, match: re.Match[str]) -> str:
        entry = self._dispatch_entries.get(match.lastgroup)
        if entry is None:
            # A nested/custom group was the last match; find the enclosing rule.
            for candidate in self._replacements:
                if match.group(candidate) is not None:
                    entry = self._dispatch_entries[candidate]
                    break
            else:
                return match.group(0)
        kind, replacement = entry
        if kind == 0:
            return replacement  # type: ignore[return-value]
        if kind == 2:
            return replacement(match)  # type: ignore[operator]
        return match.expand(replacement)  # type: ignore[arg-type]

    def _normalize_text(self, text: str, cap: int | None = None) -> str:
        """Apply the cleaner's Unicode sanitization and whitespace stages.

        ``cap`` is used by :meth:`clean` to bound input/output work. Detection
        calls this without a cap so violations past 4,000 characters are still
        found.
        """
        if cap is not None and len(text) > cap:
            text = _safe_input_prefix(text, cap)
        if not text.isascii():
            # NFKD decomposes precomposed accents/combining marks so the
            # sanitizer can drop them; NFKC is applied again after sanitizing
            # to satisfy the output normalization contract.
            text = unicodedata.normalize("NFKD", text)
            if cap is not None and len(text) > cap:
                text = _safe_input_prefix(text, cap)
            text = _sanitize_characters_slow(text)
            text = unicodedata.normalize("NFKC", text)
            if cap is not None and len(text) > cap:
                text = _safe_input_prefix(text, cap)
            text = _collapse_whitespace(text)
        else:
            # ASCII printable text contains no removable characters and its
            # only possible whitespace is ASCII space, which lets collapse skip
            # its split/join when the text is already collapsed.
            printable_ok = text.isprintable()
            text = _sanitize_characters_prechecked(text, printable_ok)
            text = _collapse_whitespace(text, space_only=printable_ok)
        return text

    def _masking_rulesets(self) -> tuple[RuleSet, ...]:
        active: list[RuleSet] = []
        if self.mask_slurs:
            active.append(SLUR_RULESET)
        if self.mask_ruleset and all(self.ruleset is not ruleset for ruleset in active):
            active.append(self.ruleset)
        return tuple(active)

    @staticmethod
    def _normalize_token(token: str) -> str:
        """Normalize a custom ruleset token to the cleaner's output form."""
        if token.isascii():
            return token
        text = unicodedata.normalize("NFKD", token)
        text = _sanitize_characters_slow(text)
        text = unicodedata.normalize("NFKC", text)
        return _collapse_whitespace(text)

    @classmethod
    def _ruleset_tokens(cls, rulesets: tuple[RuleSet, ...]) -> tuple[str, ...]:
        tokens: list[str] = []
        for ruleset in rulesets:
            for token in ruleset.names:
                normalized = cls._normalize_token(token)
                if token not in tokens:
                    tokens.append(token)
                if normalized not in tokens:
                    tokens.append(normalized)
        return tuple(tokens)

    @classmethod
    def _apply_token_rulesets(cls, text: str, rulesets: tuple[RuleSet, ...]) -> str:
        """Apply token-keyed rulesets in one left-to-right, non-rescanning pass."""
        entries = tuple(
            (
                cls._normalize_token(token),
                pattern,
            )
            for ruleset in rulesets
            for token, patterns in ruleset.rules
            for pattern in patterns
        )
        if not entries:
            return text
        protected: list[tuple[int, int]] = []
        for token in {token for ruleset in rulesets for token in ruleset.names}:
            for variant in {token, cls._normalize_token(token)}:
                if not variant:
                    continue
                start = text.find(variant)
                while start != -1:
                    protected.append((start, start + len(variant)))
                    start = text.find(variant, start + len(variant))
        protected.sort()

        def overlaps_protected(start: int, end: int) -> bool:
            return any(token_start < end and start < token_end for token_start, token_end in protected)

        parts: list[str] = []
        last = 0
        position = 0
        length = len(text)
        while position < length:
            best: tuple[int, int, str] | None = None
            for token, pattern in entries:
                match = pattern.search(text, position)
                while match is not None:
                    start, end = match.span()
                    if start != end and not overlaps_protected(start, end):
                        break
                    next_position = start + 1
                    if next_position >= length:
                        match = None
                        break
                    match = pattern.search(text, next_position)
                if match is None:
                    continue
                start, end = match.span()
                if best is None or start < best[0]:
                    best = (start, end, token)
                    if start == position:
                        break
            if best is None:
                break
            start, end, token = best
            parts.append(text[last:start])
            parts.append(token)
            last = end
            position = end
        if not parts:
            return text
        parts.append(text[last:])
        return "".join(parts)

    def clean(self, text: str) -> str:
        """Run the fixed four-stage pipeline over ``text``."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")

        cap = MAX_TEXT_LENGTH
        active_rulesets = self._masking_rulesets()
        extra_tokens = self._ruleset_tokens(active_rulesets)
        # Cap before masking, but avoid leaving a half-cut mention/emoji/markup.
        if len(text) > cap:
            text = _safe_input_prefix(text, cap)
        if active_rulesets and not text.isascii() and any(ruleset.matches(text) for ruleset in active_rulesets):
            # Slur/bypass patterns have explicit invisible-character branches
            # (for example "ni\ufe0Fa"). Mask raw matches before sanitization
            # strips those characters, then run the normal pipeline again for
            # normalized forms.
            text = self._mask(text)
            text = self._apply_token_rulesets(text, active_rulesets)
            if len(text) > cap:
                text = _truncate_output(text, cap, extra_tokens)
        text = self._normalize_text(text, cap)
        # Masking can change word boundaries (for example a shortcode or bare
        # domain immediately beside a URL/email). Re-run masking/token rulesets
        # to a fixed point so the first pass cannot leave an adjacent target
        # exposed and repeated cleaning is a no-op.
        result = self._mask_to_fixed_point(text, active_rulesets, extra_tokens)
        if not result.isascii():
            result = unicodedata.normalize("NFKC", result)
        return _truncate_output(result, cap, extra_tokens)

    def _mask_to_fixed_point(
        self,
        text: str,
        active_rulesets: tuple[RuleSet, ...],
        extra_tokens: tuple[str, ...] = (),
    ) -> str:
        current = text
        tokens = tuple(dict.fromkeys(token for token in (*_PROTECTED_TOKENS, *extra_tokens) if token))
        # Pre-existing bracket/other fixed tokens are opaque even on the first
        # pass (a literal ``[LINK]``/``[slur]``/custom token must not become
        # Markdown link syntax). Handles are exempt so raw ``@pingpong``
        # handles still mask normally.
        protected = _emitted_token_spans(current, tuple(token for token in tokens if not token.startswith("@")))
        for _ in range(8):
            masked = self._mask(current, protected)
            if active_rulesets:
                masked = self._apply_token_rulesets(masked, active_rulesets)
            if masked == current:
                return current
            current = masked
            protected = _emitted_token_spans(current, tokens)
        return current

    def violates(self, text: str) -> bool:
        """Return whether ``text`` matches any rule in :attr:`ruleset`.

        The raw text and the cleaner-normalized text are both checked so
        invisible-character bypasses are caught. Detection never truncates or
        calls :meth:`clean`, and the input is not modified.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        if self.ruleset.matches(text):
            return True
        normalized = self._normalize_text(text)
        return normalized != text and self.ruleset.matches(normalized)

    def violation_names(self, text: str) -> set[str]:
        """Return the names of every :attr:`ruleset` rule matching ``text``."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        names = self.ruleset.matching_names(text)
        normalized = self._normalize_text(text)
        if normalized != text:
            names.update(self.ruleset.matching_names(normalized))
        return names

    def violation_tokens(self, text: str) -> set[str]:
        """Alias for :meth:`violation_names`; returns matching replacement tokens."""
        return self.violation_names(text)

    def _mask(self, text: str, protected: tuple[tuple[int, int], ...] = ()) -> str:
        flags = _trigger_flags(text)
        pattern = self._pattern_for_flags(self._main_rule_specs, self._main_patterns, flags)
        if pattern is None:
            return text
        protected_starts = tuple(start for start, _ in protected)

        def overlaps_protected(start: int, end: int) -> bool:
            return bool(protected) and _spans_overlap(protected, protected_starts, start, end)

        if self._candidate_scan and len(text) >= _CANDIDATE_SCAN_MIN_LENGTH:
            positions = _candidate_positions(text, flags)
            if positions is not None:
                parts: list[str] = []
                last = 0
                ignored_until = 0
                dispatch = self._dispatch_match
                match = pattern.match
                for position in positions:
                    if position < last or position < ignored_until:
                        continue
                    found = match(text, position)
                    if found is None:
                        continue
                    if overlaps_protected(*found.span()):
                        ignored_until = found.end()
                        continue
                    parts.append(text[last:position])
                    parts.append(dispatch(found))
                    last = found.end()
                if not parts:
                    return text
                parts.append(text[last:])
                return "".join(parts)
        if not protected:
            return pattern.sub(self._dispatch_match, text)

        def dispatch_unless_protected(match: re.Match[str]) -> str:
            if overlaps_protected(*match.span()):
                return match.group(0)
            return self._dispatch_match(match)

        return pattern.sub(dispatch_unless_protected, text)


_CANDIDATE_SCAN_CLEANER_TYPES.append(TextCleaner)


__all__ = [
    "CHANNEL_TOKEN",
    "EMOJI_TOKEN",
    "LINK_TOKEN",
    "MASS_PING_TOKEN",
    "MAX_TEXT_LENGTH",
    "SLUR_LOW_TOKEN",
    "SLUR_SEVERE_TOKEN",
    "SLUR_TOKEN",
    "USER_MENTION_TOKEN",
    "Rule",
    "RuleSet",
    "SLUR_RULESET",
    "SLUR_TIER_1_RULESET",
    "SLUR_TIER_2_RULESET",
    "SLUR_TIER_ORDER",
    "SLUR_TIER_RULESET",
    "SLUR_TIERS",
    "TextCleaner",
    "slur_ruleset",
]
