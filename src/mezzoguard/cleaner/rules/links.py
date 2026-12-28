"""Link, email, autolink, and emoji shortcode rules."""

from __future__ import annotations

import re

from ..shortcodes import KNOWN_SHORTCODES
from .slurs import _with_confusables
from .tokens import EMOJI_TOKEN, LINK_TOKEN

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
    rf"(?:\[(?:IPv6:)?[0-9A-Fa-f:.]+\]|{_IPV4}|(?i:localhost)"
    rf"|(?:{_EMAIL_DOMAIN_LABEL}{_EMAIL_DOMAIN_DOT})+{_TLD})"
)
_EMAIL_CORE = (
    rf"{_EMAIL_LOCAL_PART}@{_EMAIL_DOMAIN}"
    rf"(?:@{_EMAIL_DOMAIN})*"
)
EMAIL_PATTERN = rf"(?<![^\W_])(?<!@)(?<!#){_EMAIL_CORE}(?![^\W_])"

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
_COLON_SCHEMES = _with_confusables(r"https?|hxxps?|ftp|javascript|data|vbscript|mailto")
_SCHEME = (
    r"(?i:[^\W\d_](?:[^\W_]|[+.\-])*(?<!https)(?<!http)(?<!hxxps)(?<!hxxp)(?<!ftp)://"
    rf"|(?:{_COLON_SCHEMES}):[ \t]*|www\.(?=[^\W_]))"
)
# URL bodies stop at unbalanced closing brackets rather than swallowing the
# rest of the message. Balanced parentheses/brackets/braces commonly appear in
# paths (``Foo_(bar)``, ``[::1]``) and are kept as part of the link. An
# unmatched opening parenthesis is also consumed so an incomplete path like
# ``/a(b`` does not leak its tail; an unmatched closing bracket typically
# terminates the link (``(http://x.com)next``).
_PAREN_PAIR_1 = r"\([^\s<>()]*\)"
_PAREN_PAIR_2 = rf"\([^\s<>()]*(?:{_PAREN_PAIR_1}[^\s<>()]*)*\)"
_PAREN_PAIR_3 = rf"\([^\s<>()]*(?:{_PAREN_PAIR_2}[^\s<>()]*)*\)"
_URL_BODY = (
    rf"(?:(?:[^\s<>()\[\]{{}}]++|{_PAREN_PAIR_3}|\([^\s<>()]*|\[[^\s<>\[\]]*\]|\{{[^\s<>{{}}]*\}})+)"
)

# Autolinks use the same explicit schemes and email shape as bare URLs/emails.
# Bare scheme-less hosts are not autolinks here; browsers, chat clients, and
# Markdown renderers vary widely on auto-linking ``example.com`` without a
# scheme or ``www.`` prefix.
AUTOLINK_PATTERN = rf"<(?:{_SCHEME}{_URL_BODY}|{_EMAIL_CORE})>"

# URLs are matched before emails: an address-like userinfo component inside a
# URL (or a URL containing "@") must be consumed as one link, not as an email.
# A URL immediately after a word character is still masked (the leading word
# character is left visible, but no URL leaks). Underscores are Markdown
# delimiters, not word-boundary blockers. Only explicit link forms are masked:
# schemes (``scheme://``, colon schemes), ``www.``, and email addresses.
BARE_URL_PATTERN = rf"{_SCHEME}{_URL_BODY}"

# Requires at least one letter in each name, so clock times ("12:30:45") and
# numeric ratios cannot match. URL scheme names are excluded so ":https:" in
# e.g. "<foo:https://...>" does not steal the match from the URL rule. The
# whole colon-sharing chain (":blob:cat:") is matched at once so a shared
# colon does not leave the second shortcode broken/visible. Names accept
# Unicode letters, so ":blobcаt:" (Cyrillic а) is consumed as a shortcode
# (and, not being in the known table, becomes ``:emoji:``) instead of leaking.
# A leading colon preceded by another colon is C++ scope resolution
# (``std::vector::size``), not a shortcode. The trailing word-character guard
# is intentionally omitted so a shortcode adjacent to a URL/email is masked in
# the same pass rather than only after that neighbor becomes a token.
_SHORTCODE_NAME = r"[\w.+\-]*[^\W\d_][\w.+\-]*"
SHORTCODE_PATTERN = (
    rf"(?<![^\W_]):(?!(?i:https?|hxxps?|ftp|mailto):)"
    rf"(?:(?!(?i:https?|hxxps?|ftp|mailto):){_SHORTCODE_NAME}:)+(?![^\W_])"
)
_SHORTCODE_BEFORE_COLON_PATTERN = re.compile(rf"(?<![^\W_]):(?:(?!(?i:https?|hxxps?|ftp|mailto):){_SHORTCODE_NAME}:)+$")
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
    "replace_bare_url",
    "replace_shortcode",
    "trim_url_suffix",
]
