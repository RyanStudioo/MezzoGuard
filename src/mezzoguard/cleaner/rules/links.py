"""Link, email, autolink, and emoji shortcode rules."""

from __future__ import annotations

import re

from ..shortcodes import KNOWN_SHORTCODES
from .slurs import _CONFUSABLES, _UNICODE_CONFUSABLES, _with_confusables
from .tokens import EMOJI_TOKEN, LINK_TOKEN

_SCHEME_EXTRA_CHARS = frozenset("".join(_CONFUSABLES.values()) + "".join(_UNICODE_CONFUSABLES.values()))
_SCHEME_START_RE = re.compile(r"[^\W\d_]")
_SCHEME_BODY_RE = re.compile(r"[^\W_]")


def is_scheme_start_char(char: str) -> bool:
    """Whether ``char`` can start a URL scheme (including confusable glyphs)."""
    return bool(_SCHEME_START_RE.fullmatch(char)) or char in _SCHEME_EXTRA_CHARS


def is_scheme_body_char(char: str) -> bool:
    """Whether ``char`` can appear inside a URL scheme body."""
    return bool(_SCHEME_BODY_RE.fullmatch(char)) or char in "+.-" or char in _SCHEME_EXTRA_CHARS


# Shared email/domain pieces. ``_DOMAIN_DOT`` covers bracket/parenthesis
# obfuscations, look-alike dots, and numeric HTML entities; ``_TLD`` requires
# a letter so numeric versions/times are not mistaken for domains.
_DOMAIN_DOT = r"(?:\.\.+|\.|\[\.\]|\(\.\)|\[dot\]|[\u00b7\u2022\u2027\u2219\u22c5\u3002\u30fb\uff65]|&#46;|&#x2e;)"
_TLD = r"[^\W\d_]{1,63}"
_IPV4_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IPV4 = rf"(?:{_IPV4_OCTET}\.){{3}}{_IPV4_OCTET}(?!\.\d)"

_EMAIL_LOCAL_PART = r"(?:\"(?:[^\"\\\r\n<>]|\\.)*\"|(?:[^\W_]|[-+%'])(?:[\w%+\-.]|')*)"
_EMAIL_DOMAIN_LABEL = r"\w(?:[\w-]*\w)?"
# Email domains additionally tolerate repeated dots and spaced dots
# (``foo@exam..ple.com``, ``foo@example .com``).
_EMAIL_DOMAIN_DOT = rf"(?:[ \t]*(?:{_DOMAIN_DOT})[ \t]*|\.\.+)"
_EMAIL_DOMAIN = (
    rf"(?:(?:\[(?:IPv6:)?[0-9A-Fa-f:.]+(?:%[0-9A-Za-z_.~-]+)?\]|{_IPV4}|(?i:localhost))"
    rf"(?:\.{_EMAIL_DOMAIN_LABEL})*"
    rf"|(?:{_EMAIL_DOMAIN_LABEL}{_EMAIL_DOMAIN_DOT})+{_TLD})"
)
_EMAIL_CORE = (
    rf"{_EMAIL_LOCAL_PART}@{_EMAIL_DOMAIN}"
    rf"(?:@{_EMAIL_DOMAIN})*"
)
EMAIL_PATTERN = rf"(?<![^\W_])(?<![^\W_]\.)(?<!@)(?<!#){_EMAIL_CORE}(?![^\W_])"
_EMAIL_SCHEME_SUFFIXES = tuple(
    sorted(
        {
            "https",
            "http",
            "hxxps",
            "hxxp",
            "ftp",
            "mailto",
            "javascript",
            "data",
            "vbscript",
            "ws",
            "wss",
            "ssh",
            "file",
        },
        key=len,
        reverse=True,
    )
)

# Any ``scheme://`` form is a link; colon-only schemes stay whitelisted
# (obfuscated http/hxxp/ftp plus the executable ``javascript:``/``data:``/
# ``vbscript:`` forms) so prose such as ``tel:+15551234`` or ``note: this``
# is not swallowed.
# The generic branch must not end in a well-known scheme name: otherwise
# ``foohttps://`` would be consumed from ``foo`` instead of leaving the leading
# word characters visible (``foo[LINK]``).
# The generic branch accepts Unicode letters, so a homoglyph scheme such as
# "һttp://" (Cyrillic һ) is still consumed whole instead of leaving the
# scheme text visible around the masked host.
# Colon-only schemes also accept look-alike letters (for example Cyrillic
# "һttp:" or Greek "httρ:") so a homoglyph scheme cannot leave its prefix
# visible around a masked host.
_SAFE_COLON_SCHEMES = _with_confusables(r"https?|hxxps?|ftp")
_BROAD_COLON_SCHEMES = _with_confusables(r"javascript|data|vbscript|mailto")
_COLON_SCHEMES = rf"(?:{_SAFE_COLON_SCHEMES}|{_BROAD_COLON_SCHEMES})"
_COLON_SCHEME_PREFIX_RE = re.compile(rf"^(?:{_COLON_SCHEMES}):", re.IGNORECASE)
_GENERIC_SCHEME = r"(?i:[^\W\d_](?:[^\W_]|[+.\-])*(?<!https)(?<!http)(?<!hxxps)(?<!hxxp)(?<!ftp)://)"
_SAFE_COLON_SCHEME = rf"(?:{_SAFE_COLON_SCHEMES}):[ \t]*"
_BROAD_COLON_SCHEME = rf"(?:{_BROAD_COLON_SCHEMES}):[ \t]*"
_WWW_SCHEME = r"www\.(?=[^\W\d_])"
# Colon schemes must have real payload content; slash-only and
# bracket-only payloads (``http://`` / ``mailto://`` / ``<mailto:>``) are
# incomplete schemes, not links.
_BROAD_COLON_PAYLOAD = r"(?=[^\s]*[^/\s<>])[^\s]++"
_BROAD_COLON_PAYLOAD_AUTOLINK = r"(?=[^\s>]*[^/>\s])[^\s>]++"
# URL bodies stop at unbalanced closing brackets rather than swallowing the
# rest of the message. Balanced parentheses/brackets/braces commonly appear in
# paths (``Foo_(bar)``, ``[::1]``) and are kept as part of the link. An
# unmatched opening parenthesis is also consumed so an incomplete path like
# ``/a(b`` does not leak its tail; an unmatched closing bracket typically
# terminates the link (``(http://x.com)next``). Generate enough nesting levels
# that deeply balanced paths are consumed whole.
_PAREN_PAIR = r"\([^\s<>()]*\)"
for _paren_depth in range(256):
    _PAREN_PAIR = rf"\([^\s<>()]*(?:{_PAREN_PAIR}[^\s<>()]*)*\)"
del _paren_depth
_URL_BODY = rf"(?:(?:[^\s<>()\[\]{{}}]++|{_PAREN_PAIR}|\([^\s<>()]*|\[[^\s<>\[\]]*\]|\{{[^\s<>{{}}]*\}})+)"
_SAFE_COLON_PAYLOAD = rf"(?=[^\s<>]*[^/\s<>]){_URL_BODY}"

# Autolinks use the same explicit schemes and email shape as bare URLs/emails.
# Bare scheme-less hosts are not autolinks here; browsers, chat clients, and
# Markdown renderers vary widely on auto-linking ``example.com`` without a
# scheme or ``www.`` prefix.
AUTOLINK_PATTERN = (
    r"<(?:"
    rf"{_GENERIC_SCHEME}{_URL_BODY}|{_WWW_SCHEME}{_URL_BODY}"
    rf"|{_SAFE_COLON_SCHEME}{_SAFE_COLON_PAYLOAD}"
    rf"|{_BROAD_COLON_SCHEME}{_BROAD_COLON_PAYLOAD_AUTOLINK}|{_EMAIL_CORE}"
    r")>"
)

# URLs are matched before emails: an address-like userinfo component inside a
# URL (or a URL containing "@") must be consumed as one link, not as an email.
# A URL immediately after a word character is still masked (the leading word
# character is left visible, but no URL leaks). Underscores are Markdown
# delimiters, not word-boundary blockers. Only explicit link forms are masked:
# schemes (``scheme://``, colon schemes), ``www.``, and email addresses.
BARE_URL_PATTERN = (
    rf"(?:{_GENERIC_SCHEME}{_URL_BODY}"
    rf"|{_WWW_SCHEME}{_URL_BODY}"
    rf"|{_SAFE_COLON_SCHEME}{_SAFE_COLON_PAYLOAD}"
    rf"|{_BROAD_COLON_SCHEME}{_BROAD_COLON_PAYLOAD})"
)

# Requires at least one letter in each name, so clock times ("12:30:45") and
# numeric ratios cannot match. URL scheme names are excluded so ":https:" in
# e.g. "<foo:https://...>" does not steal the match from the URL rule. The
# whole colon-sharing chain (":blob:cat:") is matched at once so a shared
# colon does not leave the second shortcode broken/visible. Names accept
# Unicode letters, so ":blobcаt:" (Cyrillic а) is consumed as a shortcode
# (and, not being in the known table, becomes ``:emoji:``) instead of leaking.
# A leading colon preceded by another colon is C++ scope resolution
# (``std::vector::size``) or markup; schemes/``www.`` after a colon are handled
# by the link rules instead of being consumed as a shortcode. Names must contain
# at least one non-digit word character; the lookahead+possessive body makes
# name matching unambiguous and avoids exponential backtracking on long
# ``:aa:aa:...`` runs.
_SHORTCODE_NAME = r"(?=[\w.+\-]*[^\W\d_])[\w.+\-]++"
_SHORTCODE_SCHEME_GUARD = r"(?!(?i:https?|hxxps?|ftp|mailto|javascript|data|vbscript):)(?!www\.)"
SHORTCODE_PATTERN = (
    rf"(?<![^\W_]):{_SHORTCODE_SCHEME_GUARD}"
    rf"(?:(?!(?i:https?|hxxps?|ftp|mailto|javascript|data|vbscript):){_SHORTCODE_NAME}:)+"
)
_SHORTCODE_BEFORE_COLON_PATTERN = re.compile(
    rf"(?<![^\W_]):{_SHORTCODE_SCHEME_GUARD}"
    rf"(?:(?!(?i:https?|hxxps?|ftp|mailto|javascript|data|vbscript):){_SHORTCODE_NAME}:)+$"
)
ANGLE_PREFIX = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")

_TRAILING_URL_PUNCTUATION = frozenset(
    ".,;:!?\"'“”‘’„‟‚‛«»‹›…"
    "。、，．「」『』【】〔〕〈〉《》…—―～・–−‐‑‒؟।॥⁆"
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
    scheme_match = _COLON_SCHEME_PREFIX_RE.match(url)
    if scheme_match is not None:
        payload_start = scheme_match.end()
        if payload_start < len(url) and url[payload_start] in ")]}>":
            return LINK_TOKEN
    trimmed, suffix = trim_url_suffix(url)
    if scheme_match is not None and len(trimmed) < scheme_match.end():
        trimmed = url[: scheme_match.end()]
        suffix = url[scheme_match.end() :]
    # Re-emit the trimmed punctuation so only the URL itself is replaced.
    return LINK_TOKEN + suffix


def replace_email(match: re.Match[str]) -> str:
    email = match.group(0)
    text = match.string
    end = match.end()
    if end < len(text) and text[end] == ":":
        lower_email = email.lower()
        for scheme in _EMAIL_SCHEME_SUFFIXES:
            if lower_email.endswith(scheme):
                candidate = email[: -len(scheme)]
                if "@" in candidate and candidate[-1:].isalnum():
                    return LINK_TOKEN + email[-len(scheme) :]
    return LINK_TOKEN


def replace_shortcode(match: re.Match[str]) -> str:
    # A shortcode-shaped pair of colons immediately after an unclosed angle
    # prefix ("<id:foo:...") is part of that construct's prefix, not a
    # standalone emoji shortcode; preserve it so inner mentions/URLs can still
    # be masked without rewriting the prefix.
    whole = match.group("shortcode")
    prefix = match.string[: match.start()]
    if prefix.endswith(":") and not _SHORTCODE_BEFORE_COLON_PATTERN.search(prefix):
        # A colon immediately after a word/colon pair is C++ scope resolution
        # (``std::vector::size``), not an emoji shortcode. Adjacent shortcodes
        # (``:zz::zz:``) are recognized because the prefix ends with a complete
        # shortcode.
        return whole
    if prefix.endswith("<"):
        return whole
    last_lt = prefix.rfind("<")
    if last_lt != -1 and ">" not in prefix[last_lt:] and ANGLE_PREFIX.match(prefix[last_lt + 1 :]):
        return whole
    names = whole[1:-1].split(":")
    if all(name.lower() in KNOWN_SHORTCODES for name in names):
        return whole
    return "".join(f":{name}:" if name.lower() in KNOWN_SHORTCODES else EMOJI_TOKEN for name in names)


__all__ = [
    "ANGLE_PREFIX",
    "AUTOLINK_PATTERN",
    "BARE_URL_PATTERN",
    "EMAIL_PATTERN",
    "SHORTCODE_PATTERN",
    "is_scheme_body_char",
    "is_scheme_start_char",
    "replace_bare_url",
    "replace_email",
    "replace_shortcode",
    "trim_url_suffix",
]
