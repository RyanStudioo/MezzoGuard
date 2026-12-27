"""Link, email, autolink, and emoji shortcode rules."""

from __future__ import annotations

import re

from ..shortcodes import KNOWN_SHORTCODES
from .tokens import EMOJI_TOKEN, LINK_TOKEN

# Shared host/domain pieces. ``_DOT`` covers the common bracket/parenthesis
# obfuscations, and ``_TLD`` requires a letter so numeric versions/times are not
# mistaken for scheme-less domains.
_DOMAIN_LABEL = r"[^\W_](?:[\w-]*[^\W_])?"
_DOMAIN_DOT = r"(?:\.|\[\.\]|\(\.\)|\[dot\])"
_TLD = r"[^\W\d_]{1,63}"
_DOMAIN = rf"(?:{_DOMAIN_LABEL}{_DOMAIN_DOT})+{_TLD}"
_IPV4 = r"(?:\d{1,3}\.){3}\d{1,3}"
_HOST = rf"(?:{_IPV4}|{_DOMAIN}|(?i:localhost))"

_EMAIL_LOCAL_PART = r"(?:\"(?:[^\"\\\r\n<>]|\\.)*\"|(?:[^\W_]|[-+%'])(?:[\w%+\-.]*))"
_EMAIL_DOMAIN_LABEL = r"\w(?:[\w-]*\w)?"
_EMAIL_DOMAIN = (
    rf"(?:\[[0-9A-Fa-f:.]+\]|{_IPV4}|(?i:localhost)"
    rf"|(?:{_EMAIL_DOMAIN_LABEL}{_DOMAIN_DOT})+{_TLD})"
)
_EMAIL_CORE = (
    rf"{_EMAIL_LOCAL_PART}@(?!(?i:ping|mass)){_EMAIL_DOMAIN}"
    rf"(?:@(?!(?i:ping|mass)){_EMAIL_DOMAIN})*"
)
EMAIL_PATTERN = rf"(?<![^\W_])(?<!@)(?<!#){_EMAIL_CORE}(?![^\W_])(?!@)"

# Autolinks use the same well-known schemes (including mailto and obfuscated
# http/hxxp) and email shape as bare URLs/emails. Allowing an inner "<" lets a
# first pass consume markup nested inside the angle construct and prevents a
# later pass from turning it into a new autolink.
AUTOLINK_PATTERN = (
    r"<(?:"
    r"(?i:(?:https?|hxxps?|ftp)://|(?:https?|hxxps?|ftp):|mailto:|www\.)[^\s>]++"
    rf"|//{_HOST}(?::\d+)?(?:/[^\s>]*)?|{_DOMAIN}|{_EMAIL_CORE}"
    r")>"
)

# URLs are matched before emails: an address-like userinfo component inside a
# URL (or a URL containing "@") must be consumed as one link, not as an email.
# A URL immediately after a word character is still masked (the leading word
# character is left visible, but no URL leaks). Underscores are Markdown
# delimiters, not word-boundary blockers, and scheme-less domains/invites and
# common obfuscations are masked too.
BARE_URL_PATTERN = (
    r"(?i:(?:https?|hxxps?|ftp)://|(?:https?|hxxps?|ftp):|mailto:|www\.)[^\s<>]++"
    rf"|//{_HOST}(?::\d+)?(?:/[^\s<>]*)?"
    rf"|(?<![^\W_])(?<!@)(?<!\.)(?<!#){_HOST}(?::\d+)?(?!@)(?:/[^\s<>]*)?(?![^\W_])(?!@)"
)

# Requires at least one letter in the name, so clock times ("12:30:45") and
# numeric ratios cannot match. URL scheme names are excluded so ":https:" in
# e.g. "<foo:https://...>" does not steal the match from the URL rule. The
# trailing lookahead prevents a shortcode from consuming the leading colon of
# an emitted ":emoji:" token.
SHORTCODE_PATTERN = r":(?!(?i:https?|hxxps?|ftp|mailto):)(?=[A-Za-z0-9_+\-]*[A-Za-z])[A-Za-z0-9_+\-]++:(?!(?i:emoji:))"
ANGLE_PREFIX = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")

_TRAILING_URL_PUNCTUATION = frozenset(
    ".,;:!?\"'“”‘’…»"
    "。、，．「」『』【】〔〕〈〉《》…—―～・"
    # Markdown delimiter/formatting characters wrapping a URL.
    "*_~`|"
)
_CLOSING_BRACKETS = {")": "(", "]": "[", "}": "{"}


def trim_url_suffix(url: str) -> tuple[str, str]:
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


def replace_bare_url(match: re.Match[str]) -> str:
    url = match.group("bare_url")
    _trimmed, suffix = trim_url_suffix(url)
    # Re-emit the trimmed punctuation so only the URL itself is replaced.
    return LINK_TOKEN + suffix


def replace_shortcode(match: re.Match[str]) -> str:
    # A shortcode-shaped pair of colons immediately after an unclosed angle
    # prefix ("<id:foo:...") is part of that construct's prefix, not a
    # standalone emoji shortcode; preserve it so inner mentions/URLs can still
    # be masked without rewriting the prefix.
    prefix = match.string[: match.start()]
    if prefix.endswith("<"):
        return match.group(0)
    last_lt = prefix.rfind("<")
    if last_lt != -1 and ">" not in prefix[last_lt:] and ANGLE_PREFIX.match(prefix[last_lt + 1 :]):
        return match.group(0)
    name = match.group("shortcode")[1:-1].lower()
    if name in KNOWN_SHORTCODES:
        return match.group(0)
    return EMOJI_TOKEN


__all__ = [
    "ANGLE_PREFIX",
    "AUTOLINK_PATTERN",
    "BARE_URL_PATTERN",
    "EMAIL_PATTERN",
    "SHORTCODE_PATTERN",
    "replace_bare_url",
    "replace_shortcode",
    "trim_url_suffix",
]
