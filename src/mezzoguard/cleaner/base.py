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
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from .shortcodes import KNOWN_SHORTCODES

LINK_TOKEN = "[LINK]"
USER_MENTION_TOKEN = "@ping"
MASS_PING_TOKEN = "@mass"
CHANNEL_TOKEN = "#chat"
EMOJI_TOKEN = ":emoji:"

MAX_TEXT_LENGTH = 4000

Replacement = str | Callable[[re.Match[str]], str]


@dataclass(frozen=True)
class Rule:
    """One named alternative in the global masking alternation."""

    name: str
    pattern: str
    replacement: Replacement  # literal (group-expanded) or callable


# ---------------------------------------------------------------------------
# Stage 1-3 and 5 helpers: normalization and whitespace
# ---------------------------------------------------------------------------

_ZWJ = "\u200d"
_EXTRA_INVISIBLE = frozenset({"\u034f"})  # combining grapheme joiner (Mn, not Cf)
_EMOJI_TAG_RANGE = (0xE0020, 0xE007F)
_BLACK_FLAG = 0x1F3F4
_BLACK_FLAG_CHAR = chr(_BLACK_FLAG)

# ASCII has no Cf/Cs/extra-invisible characters, so a tiny prebuilt table
# handles the common case without building the full Unicode table.
_ASCII_CONTROL_TABLE = {
    cp: None for cp in range(128) if unicodedata.category(chr(cp)) == "Cc" and not chr(cp).isspace()
}

# Built lazily on the first non-ASCII input. Maps every removed character
# (Cf, Cs, non-whitespace Cc, U+034F) to None, except ZWJ which is decided
# contextually by _sanitize_characters.
_SANITIZE_TABLE: dict[int, None] | None = None


def _get_sanitize_table() -> dict[int, None]:
    global _SANITIZE_TABLE
    if _SANITIZE_TABLE is None:
        table: dict[int, None] = {}
        for cp in range(0x110000):
            if cp == 0x200D:
                continue
            char = chr(cp)
            category = unicodedata.category(char)
            if (
                category == "Cs"
                or (category == "Cc" and not char.isspace())
                or category == "Cf"
                or char in _EXTRA_INVISIBLE
            ):
                table[cp] = None
        _SANITIZE_TABLE = table
    return _SANITIZE_TABLE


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


def _sanitize_characters_slow(text: str) -> str:
    """Remove invisible format characters, lone surrogates, and control chars.

    Every ``Cf`` character is removed except:

    * a ZWJ that joins two pictographs, so family/role emoji survive; and
    * tag characters inside an emoji tag sequence (subdivision flags), which are
      part of the grapheme even though they are technically format characters.

    Lone surrogates (``Cs``) are dropped so the result is always encodable as
    UTF-8. Non-whitespace control characters (``Cc``, e.g. NUL, ESC, DEL, and
    C1 controls) are also dropped; whitespace controls (tab, newline, ...) are
    kept so the following whitespace collapse turns them into a single space.
    """
    output: list[str] = []
    in_emoji_tag_sequence = False

    for index, char in enumerate(text):
        codepoint = ord(char)
        category = unicodedata.category(char)

        if char == _ZWJ:
            next_char = text[index + 1] if index + 1 < len(text) else ""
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

        if category == "Cf" or char in _EXTRA_INVISIBLE:
            continue

        if codepoint == _BLACK_FLAG:
            in_emoji_tag_sequence = True
        elif codepoint not in {0xFE0E, 0xFE0F} and not 0xE0100 <= codepoint <= 0xE01EF:
            in_emoji_tag_sequence = False

        output.append(char)

    return "".join(output)


def _has_pictograph_before_parts(parts: list[str]) -> bool:
    for part in reversed(parts):
        for char in reversed(part):
            if _is_emoji_extension(char):
                continue
            return _is_pictographic(char)
    return False


def _sanitize_characters(text: str) -> str:
    """Fast path for :func:`_sanitize_characters_slow` using str.translate."""
    return _sanitize_characters_prechecked(text, text.isprintable() and "\u034f" not in text)


def _sanitize_characters_prechecked(text: str, printable_ok: bool) -> str:
    # Everything removed below is category C* (Cf, Cs, non-whitespace Cc),
    # hence non-printable — except U+034F, a printable Mn that is removed
    # explicitly (folded into ``printable_ok`` by the caller). Clean text (the
    # common case) is returned without a copy; anything with a ZWJ or tag
    # sequence is Cf and falls through.
    if printable_ok:
        return text
    if text.isascii():
        return text.translate(_ASCII_CONTROL_TABLE)
    if _BLACK_FLAG_CHAR in text:
        # Emoji tag sequences need the stateful black-flag handling.
        return _sanitize_characters_slow(text)

    table = _get_sanitize_table()
    if _ZWJ not in text:
        return text.translate(table)

    # Translate between ZWJs so the bulk removal stays in C, and decide each
    # ZWJ against the same neighbors the slow loop would see.
    parts: list[str] = []
    last = 0
    index = text.find(_ZWJ)
    while index != -1:
        chunk = text[last:index].translate(table)
        if chunk:
            parts.append(chunk)
        next_char = text[index + 1] if index + 1 < len(text) else ""
        if next_char and _is_pictographic(next_char) and _has_pictograph_before_parts(parts):
            parts.append(_ZWJ)
        last = index + 1
        index = text.find(_ZWJ, index + 1)
    tail = text[last:].translate(table)
    if tail:
        parts.append(tail)
    return "".join(parts)


# ---------------------------------------------------------------------------
# Stage 4 rules: links, emails, and the platform-independent emoji rule
# ---------------------------------------------------------------------------

# Markdown inline links/images are matched as a whole so that a prose "](...)"
# cannot be mistaken for a link. The callable re-emits the link text after
# masking it with the non-Markdown rules, so mentions inside the text are still
# masked, and replaces the destination/title with the link token.
_MARKDOWN_LINK_PATTERN = (
    # The [LINK] guard sits inside md_prefix so it is only evaluated at a
    # "[" (or "![") position instead of at every character.
    r"(?P<md_prefix>!?\[(?!(?i:LINK)\]\())"
    r"(?P<md_text>[^\[\]\n]*)"
    r"\]\("
    # Prefer a properly balanced destination, then fall back to "anything up to
    # the next paren" so a malformed destination is still consumed on this pass.
    r"(?:<[^<>\n]*>|[^()\s]+(?:\([^()\s]*\)[^()\s]*)*|[^)\s]+)"
    r"(?:\s+(?:\"[^\"\n]*\"|'[^'\n]*'))?"
    r"\s*\)"
)

# Autolinks use the same well-known schemes as bare URLs. Allowing an inner
# "<" lets a first pass consume markup nested inside the angle construct and
# prevents a later pass from turning it into a new autolink. The email form uses
# the same ASCII shape (and token guard) as the global email rule.
_AUTOLINK_PATTERN = (
    r"<(?:"
    r"(?i:https?)://[^\s>]++|(?i:ftp)://[^\s>]++|(?i:www\.)[^\s>]++"
    r"|[A-Za-z0-9_%+\-]++(?:\.[A-Za-z0-9_%+\-]++)*+@(?!(?i:ping|mass))"
    r"(?:[A-Za-z0-9\-]++\.)+[A-Za-z]{2,63})>"
)

# URLs are matched before emails: an address-like userinfo component inside a
# URL (or a URL containing "@") must be consumed as one link, not as an email.
_BARE_URL_PATTERN = r"(?<![\w@])(?i:(?:https?|ftp)://|www\.)[^\s<>]++"

_EMAIL_PATTERN = (
    r"(?<![Mm][Aa][Ii][Ll][Tt][Oo]:)(?<![\w@#])"
    # Local parts cannot contain whitespace or @, so require an @ before the
    # next whitespace to avoid backtracking through long non-email words.
    r"(?=[^@\s]*@)"
    r"[A-Za-z0-9_%+\-]++(?:\.[A-Za-z0-9_%+\-]++)*+"
    # Never absorb an emitted user/mass token as the address separator.
    r"@(?!(?i:ping|mass))"
    r"(?:[A-Za-z0-9\-]++\.)+[A-Za-z]{2,63}"
    r"(?![@\w\-/#])"
)

# Requires at least one letter in the name, so clock times ("12:30:45") and
# numeric ratios cannot match. The trailing lookahead prevents a shortcode from
# consuming the leading colon of an emitted ":emoji:" token.
_SHORTCODE_PATTERN = r":(?=[A-Za-z0-9_+\-]*[A-Za-z])[A-Za-z0-9_+\-]++:(?!(?i:emoji:))"

_TRAILING_URL_PUNCTUATION = frozenset(".,;:!?\"'“”‘’…»")
_CLOSING_BRACKETS = {")": "(", "]": "[", "}": "{"}


def _trim_url_suffix(url: str) -> tuple[str, str]:
    """Split punctuation/unbalanced brackets off the end of a bare URL."""
    end = len(url)
    while True:
        previous_end = end
        while end and url[end - 1] in _TRAILING_URL_PUNCTUATION:
            end -= 1
        while end:
            closing = url[end - 1]
            opening = _CLOSING_BRACKETS.get(closing)
            if opening is None:
                break
            candidate = url[:end]
            if candidate.count(closing) <= candidate.count(opening):
                break
            end -= 1
        if end == previous_end:
            break
    return url[:end], url[end:]


def _replace_bare_url(match: re.Match[str]) -> str:
    url = match.group("bare_url")
    trimmed, suffix = _trim_url_suffix(url)
    # Re-emit the trimmed punctuation so only the URL itself is replaced.
    return LINK_TOKEN + suffix


def _replace_shortcode(match: re.Match[str]) -> str:
    name = match.group("shortcode")[1:-1].lower()
    if name in KNOWN_SHORTCODES:
        return match.group(0)
    return EMOJI_TOKEN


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
    "discord_mass_ping": ("at", r"(?<![\w@])@"),
    "twitter_handle": ("at", r"(?<![\w@])@"),
    "reddit_user": ("reddit", r"(?<![\w/])/?"),
    "reddit_subreddit": ("reddit", r"(?<![\w/])/?"),
}

# All case spellings of the "www." URL prefix, most common first.
_WWW_VARIANTS = ("www.", "WWW.", "Www.", "wWw.", "WWw.", "wWW.", "wwW.", "WwW.")

# Local-part characters accepted by the email rule (including the Unicode
# case-insensitive equivalents of "i"), plus the dot separator.
_EMAIL_LOCAL_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_%+-\u0130\u0131.")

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


def _email_candidate_starts(text: str, at_positions: list[int]) -> list[int]:
    """Positions that can start an email match ending at one of ``at_positions``."""
    starts: list[int] = []
    local_chars = _EMAIL_LOCAL_CHARS
    for at in at_positions:
        index = at - 1
        if index < 0 or text[index] not in local_chars:
            continue
        run_start = index
        index -= 1
        while index >= 0 and text[index] in local_chars:
            run_start = index
            index -= 1
        for start in range(run_start, at):
            if text[start] == ".":
                continue
            if start == 0:
                starts.append(start)
                continue
            previous = text[start - 1]
            # Python's ``\w`` is exactly ``str.isalnum()`` plus underscore.
            if not (previous.isalnum() or previous == "_" or previous in "@#"):
                starts.append(start)
    return starts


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
        # with equal lengths every position maps one-to-one. (The long-s
        # codepoint U+017F is handled explicitly in the https check below.)
        if len(lower) != len(text):
            return None
        if flags & _TRIGGER_URL:
            start = 0
            while True:
                index = lower.find("://", start)
                if index < 0:
                    break
                if index >= 5 and (
                    lower.startswith("https", index - 5, index)
                    or (text[index - 1] == "\u017f" and lower.startswith("http", index - 5, index - 1))
                ):
                    positions.append(index - 5)
                elif index >= 4 and lower.startswith("http", index - 4, index):
                    positions.append(index - 4)
                elif index >= 3 and lower.startswith("ftp", index - 3, index):
                    positions.append(index - 3)
                start = index + 3
            start = 0
            while True:
                index = lower.find("www.", start)
                if index < 0:
                    break
                positions.append(index)
                start = index + 1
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
    has_colon = ":" in text
    if has_colon:
        flags |= _TRIGGER_COLON
    if "](" in text:
        flags |= _TRIGGER_MD_LINK
    if len(text) < 1000:
        # lower() is allocation-cheap on short texts. The "://" scan is
        # skipped when there is no colon, and the u//r/ scans when there is
        # no slash.
        lower = text.lower()
        if (has_colon and "://" in text) or "www." in lower:
            flags |= _TRIGGER_URL
        if "/" in text and ("u/" in lower or "r/" in lower):
            flags |= _TRIGGER_REDDIT
    else:
        # On long texts lower() and a case-insensitive regex search both cost
        # more than explicit scans: u/r have only two cases each, every
        # mixed-case spelling of "www." is listed in _WWW_VARIANTS, and the
        # w/W presence guard (two memchr-speed scans) skips the variant scans
        # entirely for texts without either letter.
        if (has_colon and "://" in text) or (
            ("w" in text or "W" in text) and any(variant in text for variant in _WWW_VARIANTS)
        ):
            flags |= _TRIGGER_URL
        if "/" in text and ("u/" in text or "U/" in text or "r/" in text or "R/" in text):
            flags |= _TRIGGER_REDDIT
    return flags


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

    The rule set and its order are standardized; there are no per-cleaner
    options. Use :class:`~mezzoguard.cleaner.platforms.DiscordCleaner`,
    :class:`~mezzoguard.cleaner.platforms.RedditCleaner`, or
    :class:`~mezzoguard.cleaner.platforms.TwitterCleaner` to add a platform
    rule block. The base class itself is usable and masks links, emails, and
    unknown emoji shortcodes but no mentions.
    """

    platform = "generic"

    def __init__(self) -> None:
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
            rules.append(Rule("markdown_link", _MARKDOWN_LINK_PATTERN, self._replace_markdown))
        rules.extend(
            [
                Rule("autolink", _AUTOLINK_PATTERN, LINK_TOKEN),
                Rule("bare_url", _BARE_URL_PATTERN, _replace_bare_url),
                # Email addresses always collapse to the same link token as URLs.
                Rule("email", _EMAIL_PATTERN, LINK_TOKEN),
            ]
        )
        return rules

    def _platform_rules(self) -> list[Rule]:
        return []

    def _platform_and_shortcode_rules(self) -> list[Rule]:
        rules = self._platform_rules()
        # The shortcode rule is last: the Discord custom-emoji rule must see
        # "<:name:id>" before ":name:" can match inside it.
        rules.append(Rule("shortcode", _SHORTCODE_PATTERN, _replace_shortcode))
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

    def clean(self, text: str) -> str:
        """Run the fixed four-stage pipeline over ``text``."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")

        cap = MAX_TEXT_LENGTH
        # Cap before masking. NFKC is the identity on ASCII (and unicodedata
        # would short-circuit it anyway via the cached ascii flag), so only
        # non-ASCII text is normalized — and only that path can expand past
        # the cap, hence the second, guarded slice.
        if len(text) > cap:
            text = text[:cap]
        if not text.isascii():
            text = unicodedata.normalize("NFKC", text)
            if len(text) > cap:
                text = text[:cap]
        # Printable text contains no removable characters (all removals are
        # category C*, plus U+034F which is excluded here) and its only
        # possible whitespace is ASCII space, which lets the collapse stage
        # skip its split/join when the text is already collapsed.
        printable_ok = text.isprintable() and "\u034f" not in text
        text = _sanitize_characters_prechecked(text, printable_ok)
        text = _collapse_whitespace(text, space_only=printable_ok)
        # No post-mask collapse: replacements are whitespace-free tokens (or
        # verbatim matches containing no whitespace), so the collapsed form
        # above is preserved exactly.
        return self._mask(text)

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
    "USER_MENTION_TOKEN",
    "Rule",
    "TextCleaner",
]
