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
from collections.abc import Callable, Iterable, Mapping
from functools import lru_cache

from .rules.core import Replacement, Rule, RuleSet
from .rules.links import (
    AUTOLINK_PATTERN,
    BARE_URL_PATTERN,
    EMAIL_PATTERN,
    SHORTCODE_PATTERN,
    replace_bare_url,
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


def _is_pictographic(char: str) -> bool:
    """Best-effort Extended_Pictographic check without an extra dependency."""
    codepoint = ord(char)
    if (
        0x1F000 <= codepoint <= 0x1FAFF
        or 0x2600 <= codepoint <= 0x27BF
        or 0x1F1E6 <= codepoint <= 0x1F1FF
        or 0x2300 <= codepoint <= 0x23FF
        or 0x2B00 <= codepoint <= 0x2BFF
        or 0x2190 <= codepoint <= 0x21FF
        or codepoint in {0x3030, 0x303D, 0x3297, 0x3299}
    ):
        return True
    return unicodedata.category(char) == "So"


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
    if _has_pictograph_before(output):
        return True
    if char == "\u20e3":
        return _last_base_before_marks(output) in _KEYCAP_BASES
    if char in {"\ufe0e", "\ufe0f"} and next_char == "\u20e3":
        return _last_base_before_marks(output) in _KEYCAP_BASES
    return False


def _next_visible_char(text: str, start: int) -> str:
    """Return the next character that survives sanitization after ``start``."""
    for char in text[start:]:
        category = unicodedata.category(char)
        if (
            char in _FILLER_CHARS
            or char in _EXTRA_INVISIBLE
            or category in {"Cf", "Cs"}
            or (category == "Cc" and not char.isspace())
        ):
            continue
        return char
    return ""


def _sanitize_characters_slow(text: str) -> str:
    """Remove invisibles, controls, fillers, and non-emoji combining marks.

    Every ``Cf`` character is removed except:

    * a ZWJ that joins two pictographs, so family/role emoji survive; and
    * tag characters inside an emoji tag sequence (subdivision flags), which are
      part of the grapheme even though they are technically format characters.

    Lone surrogates (``Cs``) are dropped so the result is always encodable as
    UTF-8. Non-whitespace control characters (``Cc``, e.g. NUL, ESC, DEL, and
    C1 controls) are also dropped; whitespace controls (tab, newline, ...) are
    kept so the following whitespace collapse turns them into a single space.
    Combining marks and variation selectors are dropped unless they belong to an
    emoji or keycap sequence, and non-``Cf`` filler characters are dropped too.
    """
    output: list[str] = []
    in_emoji_tag_sequence = False

    for index, char in enumerate(text):
        codepoint = ord(char)
        category = unicodedata.category(char)

        if char == _ZWJ:
            next_char = _next_visible_char(text, index + 1)
            if next_char and _has_pictograph_before(output) and _is_pictographic(next_char):
                output.append(char)
            continue

        if _EMOJI_TAG_RANGE[0] <= codepoint <= _EMOJI_TAG_RANGE[1]:
            if in_emoji_tag_sequence:
                output.append(char)
                if codepoint == _EMOJI_TAG_RANGE[1]:
                    in_emoji_tag_sequence = False
            continue

        if category == "Cs" or (category == "Cc" and not char.isspace()):
            continue

        if category == "Cf" or char in _EXTRA_INVISIBLE or char in _FILLER_CHARS:
            continue

        if _is_removable_mark(char):
            next_char = text[index + 1] if index + 1 < len(text) else ""
            if not _keep_mark(char, next_char, output):
                continue

        if codepoint == _BLACK_FLAG:
            in_emoji_tag_sequence = True
        elif codepoint not in {0xFE0E, 0xFE0F} and not 0xE0100 <= codepoint <= 0xE01EF:
            in_emoji_tag_sequence = False

        output.append(char)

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
    "discord_protected_markup": _TRIGGER_LT,
    "reddit_user": _TRIGGER_REDDIT,
    "reddit_subreddit": _TRIGGER_REDDIT,
    "twitter_handle": _TRIGGER_AT,
    "shortcode": _TRIGGER_COLON,
}

# Shared prefixes for the factored platform rule groups.
_AT_RULE_PREFIX = r"(?<![^\W_])(?<!@)@"
_REDDIT_RULE_PREFIX = r"(?<![^\W_])(?<!/)/?"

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


def _add_domain_candidate_starts(text: str, label_end: int, out: list[int]) -> None:
    """Add the possible start positions of a domain label ending at ``label_end``."""
    index = label_end - 1
    while index >= 0 and (text[index].isalnum() or text[index] in "_-"):
        index -= 1
    for start in range(index + 1, label_end):
        out.append(start)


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
        _append_find_all(text, "<", positions)
    if flags & _TRIGGER_AT:
        start = 0
        while True:
            index = text.find("@", start)
            if index < 0:
                break
            positions.append(index)
            at_positions.append(index)
            start = index + 1
    if flags & _TRIGGER_COLON:
        _append_find_all(text, ":", positions)

    if flags & (_TRIGGER_URL | _TRIGGER_REDDIT):
        lower = text.lower()
        # The only codepoint whose lowercase mapping changes length is U+0130;
        # with equal lengths every position maps one-to-one.
        if len(lower) != len(text):
            return None
        if flags & _TRIGGER_URL:
            for prefix in ("https:", "http:", "hxxps:", "hxxp:", "ftp:", "mailto:", "www."):
                _append_find_all(lower, prefix, positions)
            _append_find_all(lower, "//", positions)
            # Scheme-less domains can start at the beginning of any label
            # before a plain or obfuscated dot. Add every character in the
            # preceding label run as a safe superset.
            for dot_match in re.finditer(r"\.|\[\.\]|\(\.\)|\[dot\]", lower):
                _add_domain_candidate_starts(text, dot_match.start(), positions)
        if flags & _TRIGGER_REDDIT:
            for prefix in ("u/", "r/"):
                start = 0
                while True:
                    index = lower.find(prefix, start)
                    if index < 0:
                        break
                    positions.append(index)
                    if index > 0 and text[index - 1] == "/":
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
    if "<" in text:
        flags |= _TRIGGER_LT
    if ":" in text:
        flags |= _TRIGGER_COLON
    if "](" in text:
        flags |= _TRIGGER_MD_LINK
    lower = text.lower()
    if (
        "." in text
        or "//" in text
        or "www." in lower
        or "http:" in lower
        or "https:" in lower
        or "hxxp:" in lower
        or "hxxps:" in lower
        or "ftp:" in lower
        or "mailto:" in lower
    ):
        flags |= _TRIGGER_URL
    if "/" in text and ("u/" in lower or "r/" in lower):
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


def _safe_input_prefix(text: str, cap: int) -> str:
    """Cap ``text`` without leaving a half-cut token/markup/emoji at the end."""
    if len(text) <= cap:
        return text
    cut = cap
    # Do not leave half of an angle construct or partial mass ping/handle/email.
    last_lt = text.rfind("<", 0, cut)
    if last_lt != -1 and ">" not in text[last_lt:cut]:
        next_gt = text.find(">", cut)
        if next_gt != -1 or not any(char.isspace() for char in text[last_lt:cut]):
            cut = min(cut, last_lt)
    last_colon = text.rfind(":", 0, cut)
    if last_colon != -1:
        tail = text[last_colon + 1 : cut]
        if not any(char.isspace() or char == ":" for char in tail) and all(
            char.isalnum() or char in "_+-" for char in tail
        ):
            probe = cut
            while probe < len(text) and (text[probe].isalnum() or text[probe] in "_+-"):
                probe += 1
            if probe < len(text) and text[probe] == ":":
                cut = min(cut, last_colon)
    at_match = re.search(r"@[A-Za-z0-9_]*$", text[:cut])
    if at_match and cut < len(text) and (text[cut].isalnum() or text[cut] == "_"):
        cut = min(cut, at_match.start())
    # Do not leave half of a Markdown delimiter run dangling at the cap.
    if cut < len(text) and not text[cut].isspace():
        start = cut
        while start > 0 and text[start - 1] in "*_~`|":
            start -= 1
        if start < cut and (start == 0 or not text[start - 1].isalnum()):
            cut = min(cut, start)
    prefix = text[:cut]
    # Do not leave half of a URL scheme at the cap.
    if cut < len(text) and not text[cut].isspace() and text[cut] not in "<>":
        for match in re.finditer(r"(?i)(?:https?|hxxps?|ftp):(?://)?|mailto:|www\.|(?<![:/\w])//", prefix):
            if not any(char.isspace() for char in prefix[match.start() :]):
                cut = min(cut, match.start())
    if _boundary_splits_grapheme(text, cut):
        cut = _grapheme_start(text, cut)
    return text[:cut]


def _truncate_output(text: str, cap: int, extra_tokens: tuple[str, ...] = ()) -> str:
    """Cap output without splitting an emitted token, emoji, or delimiter run."""
    if len(text) <= cap:
        return text
    cut = cap
    tokens = (LINK_TOKEN, USER_MENTION_TOKEN, MASS_PING_TOKEN, CHANNEL_TOKEN, EMOJI_TOKEN, SLUR_TOKEN, *extra_tokens)
    while True:
        moved = False
        window_start = max(0, cut - 16)
        for token in tokens:
            index = text.find(token, window_start)
            while index != -1 and index < cut:
                if index + len(token) > cut:
                    cut = index
                    moved = True
                    break
                index = text.find(token, index + 1)
            if moved:
                break
        if not moved:
            break
    if _boundary_splits_grapheme(text, cut):
        cut = _grapheme_start(text, cut)
    if 0 < cut < len(text) and text[cut - 1] in "*_~`|" and text[cut] == text[cut - 1]:
        delimiter = text[cut - 1]
        while cut > 0 and text[cut - 1] == delimiter:
            cut -= 1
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
                # Email addresses always collapse to the same link token as URLs.
                Rule("email", EMAIL_PATTERN, LINK_TOKEN),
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
    def _ruleset_tokens(rulesets: tuple[RuleSet, ...]) -> tuple[str, ...]:
        return tuple(token for ruleset in rulesets for token in ruleset.names)

    @staticmethod
    def _apply_token_rulesets(text: str, rulesets: tuple[RuleSet, ...]) -> str:
        """Apply token-keyed rulesets in one left-to-right, non-rescanning pass."""
        entries = tuple(
            (token, pattern) for ruleset in rulesets for token, patterns in ruleset.rules for pattern in patterns
        )
        if not entries:
            return text
        protected: list[tuple[int, int]] = []
        for token in {token for ruleset in rulesets for token in ruleset.names}:
            start = text.find(token)
            while start != -1:
                protected.append((start, start + len(token)))
                start = text.find(token, start + len(token))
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
        # No post-mask collapse: replacements are whitespace-free tokens (or
        # verbatim matches containing no whitespace), so the collapsed form
        # above is preserved exactly.
        result = self._mask(text)
        if active_rulesets:
            result = self._apply_token_rulesets(result, active_rulesets)
        if not result.isascii():
            result = unicodedata.normalize("NFKC", result)
        return _truncate_output(result, cap, extra_tokens)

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

    def _mask(self, text: str) -> str:
        flags = _trigger_flags(text)
        pattern = self._pattern_for_flags(self._main_rule_specs, self._main_patterns, flags)
        if pattern is None:
            return text
        if self._candidate_scan and len(text) >= _CANDIDATE_SCAN_MIN_LENGTH:
            positions = _candidate_positions(text, flags)
            if positions is not None:
                parts: list[str] = []
                last = 0
                dispatch = self._dispatch_match
                match = pattern.match
                for position in positions:
                    if position < last:
                        continue
                    found = match(text, position)
                    if found is None:
                        continue
                    parts.append(text[last:position])
                    parts.append(dispatch(found))
                    last = found.end()
                if not parts:
                    return text
                parts.append(text[last:])
                return "".join(parts)
        return pattern.sub(self._dispatch_match, text)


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
