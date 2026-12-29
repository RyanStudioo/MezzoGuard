"""Platform-specific cleaners built on the shared :class:`TextCleaner` pipeline.

Each subclass only contributes its ordered platform rule block; normalization,
link/email masking, and the emoji rule are shared and therefore identical across
platforms. Rules are listed most-specific first because the combined alternation
resolves overlaps in list order.
"""

from __future__ import annotations

import re

from .base import (
    _ANGLE_LEFT_CHARS,
    _ANGLE_RIGHT_CHARS,
    _AT_RULE_PREFIX,
    _CANDIDATE_SCAN_CLEANER_TYPES,
    _REDDIT_RULE_PREFIX,
    _REDDIT_SLASH_CHARS,
    CHANNEL_TOKEN,
    EMOJI_TOKEN,
    LINK_TOKEN,
    MASS_PING_TOKEN,
    USER_MENTION_TOKEN,
    Rule,
    TextCleaner,
)
from .rules.links import _URL_BODY, trim_url_suffix

# ---------------------------------------------------------------------------
# Discord
# ---------------------------------------------------------------------------

# Mass pings are plain text, unlike other Discord markup. They are matched as
# exact literal text only ("@here"/"@everyone", case-insensitively after NFKC
# normalization) — not with look-alike letters or separators — because Discord
# itself only triggers the ping for the exact token; a homoglyph such as
# "@еveryone" does not ping anyone and is deliberately left alone here. The
# lookarounds keep "@everyone123", "x@everyone", and "@@everyone" untouched
# while treating Markdown underscore delimiters as boundaries; chained
# "@everyone@user" is consumed as one token so the second "@" cannot hide
# behind the first.
_DISCORD_MASS_PING = rf"{_AT_RULE_PREFIX}(?i:here|everyone)(?:@[\w]+)*(?![^\W_])"
# Snowflake ids are decimal digits; ``\d`` already covers non-ASCII decimal
# digits (Arabic-Indic, Devanagari, …), and the extra ranges cover circled /
# dingbat digit glyphs that NFKC does not fold (double-circled ⓵, dingbat
# negative-circled ❶, circled sans ➀).
_ID_DIGITS = r"(?:\d|[\u24f5-\u24fe\u2776-\u277f\u2780-\u2789\u24ff])"
_LT = rf"[{_ANGLE_LEFT_CHARS}]"
_GT = rf"[{_ANGLE_RIGHT_CHARS}]"
_ANGLE_BODY = rf"[^{_ANGLE_LEFT_CHARS}{_ANGLE_RIGHT_CHARS}\s]"
# Malformed mentions/channels (trailing junk or whitespace before ``>``) are
# consumed whole too, so ``<@123abc>`` and ``<@123 >`` cannot leak fragments.
_ANGLE_TAIL = rf"[^{_ANGLE_RIGHT_CHARS}\n]*"
_DISCORD_ROLE = rf"{_LT}@&{_ID_DIGITS}+{_ANGLE_TAIL}{_GT}"
_DISCORD_USER = rf"{_LT}@!?{_ID_DIGITS}+{_ANGLE_TAIL}{_GT}"
_DISCORD_CHANNEL = rf"{_LT}#{_ID_DIGITS}+{_ANGLE_TAIL}{_GT}"
# The ":emoji:" token is reserved: an angle construct produced by a generated
# token must not be re-interpreted as a custom server emoji on a later pass.
# Broad name/id shapes consume malformed/truncated custom-emoji forms whole so
# the shortcode rule cannot rewrite only an inner part and leave a fragment.
# The closing angle bracket is optional so an unclosed malformed form
# (``<:smile:123``) is still consumed rather than leaking a piece.
_DISCORD_CUSTOM_EMOJI = rf"{_LT}(?!(?i:a?:emoji:))[aA]?:[\w~+\-]+:[A-Za-z0-9_-]*{_GT}?"

# Timestamps, slash commands, and the simple "<id:...>" construct are not
# modified. Unknown "<word:...>" constructs are not protected wholesale, so
# URLs or mass pings inside them are still masked. The slash branch is
# tempered so it cannot shield a ``://`` URL or an ``@`` mention/email that
# someone embeds after the slash (``</x:https://evil.com>``, ``</x:@here>``).
_DISCORD_PROTECTED_MARKUP = (
    rf"{_LT}(?:[tT]:\d+(?::[tTdDfFR])?|/(?:(?!://|@|(?i:discord\.gg)){_ANGLE_BODY})+|[iI][dD]:[A-Za-z0-9_=-]+){_GT}"
)

# Discord auto-links bare ``discord.gg`` invites even without a scheme or
# ``www.`` prefix. This is the only bare-domain exception in the Discord
# cleaner; generic scheme-less domains stay untouched everywhere else.
_DISCORD_INVITE = (
    rf"(?<![^\W_])(?<!-)(?<![@{_REDDIT_SLASH_CHARS}])(?<![^\W_]\.)"
    rf"discord\.gg(?!(?:[^\W_]|-)|\.(?=[\w-]))"
    rf"(?::\d+)?(?:[/?#](?:{_URL_BODY})?)?(?![^\W_])"
)


def _replace_protected_markup(match: re.Match[str]) -> str:
    # Reproduced verbatim. group(0) is the whole "<...>" construct whether the
    # rule is factored into the shared angle group or stands alone.
    return match.group(0)


def _replace_discord_invite(match: re.Match[str]) -> str:
    _trimmed, suffix = trim_url_suffix(match.group(0))
    return LINK_TOKEN + suffix


def _discord_rules() -> list[Rule]:
    return [
        Rule("discord_invite", _DISCORD_INVITE, _replace_discord_invite),
        Rule("discord_mass_ping", _DISCORD_MASS_PING, MASS_PING_TOKEN),
        Rule("discord_role", _DISCORD_ROLE, USER_MENTION_TOKEN),
        Rule("discord_user", _DISCORD_USER, USER_MENTION_TOKEN),
        Rule("discord_channel", _DISCORD_CHANNEL, CHANNEL_TOKEN),
        Rule("discord_custom_emoji", _DISCORD_CUSTOM_EMOJI, EMOJI_TOKEN),
        Rule("discord_protected_markup", _DISCORD_PROTECTED_MARKUP, _replace_protected_markup),
    ]


class DiscordCleaner(TextCleaner):
    """Discord-aware cleaner.

    Handles mass pings, role/user mentions, channels, and custom server emoji.
    Timestamps, slash commands, generic ``<id:...>`` markup, and spoilers are
    left alone. Plain ``@name``/``#channel`` text is deliberately not masked
    because it is indistinguishable from prose and colour codes.
    """

    platform = "discord"

    def _platform_rules(self) -> list[Rule]:
        return _discord_rules()


# ---------------------------------------------------------------------------
# Reddit
# ---------------------------------------------------------------------------

# The optional leading slash is inside the rule so "/u/name" collapses as a
# whole instead of leaving a stray slash behind. Both boundaries reject
# alphanumeric characters and slashes (but allow Markdown underscores),
# keeping names inside longer paths intact while matching `_u/name_`.
# Names accept Unicode letters/digits, so look-alike glyphs (``u/аlice`` with
# a Cyrillic а, ``r/ρython``) mask the same way as ASCII names; a trailing
# underscore is still left as a Markdown delimiter.
# The slash itself also accepts fraction/division-slash look-alikes.
_REDDIT_SLASH = rf"[{_REDDIT_SLASH_CHARS}]"
_REDDIT_USER = rf"{_REDDIT_RULE_PREFIX}[uU]{_REDDIT_SLASH}[^\W_](?:[\w-]*(?:[^\W_]|-))?(?!{_REDDIT_SLASH})(?![^\W_])"
_REDDIT_SUBREDDIT = (
    rf"{_REDDIT_RULE_PREFIX}[rR]{_REDDIT_SLASH}[^\W_](?:[\w-]*(?:[^\W_]|-))?(?!{_REDDIT_SLASH})(?![^\W_])"
)


def _reddit_rules() -> list[Rule]:
    return [
        Rule("reddit_user", _REDDIT_USER, USER_MENTION_TOKEN),
        Rule("reddit_subreddit", _REDDIT_SUBREDDIT, CHANNEL_TOKEN),
    ]


class RedditCleaner(TextCleaner):
    """Reddit-aware cleaner for ``u/``, ``/u/``, ``r/``, and ``/r/`` references.

    ``@name`` is not a native Reddit mention and is left untouched. Blockquote
    markers, media links, and all ordinary Markdown syntax are preserved (media
    URLs are still masked by the shared link rules).
    """

    platform = "reddit"

    def _platform_rules(self) -> list[Rule]:
        return _reddit_rules()


# ---------------------------------------------------------------------------
# Twitter / X
# ---------------------------------------------------------------------------

# Email addresses and URLs are consumed by earlier shared rules. The lookbehind
# additionally protects "@@name" and any handle directly attached to a word,
# while allowing Markdown underscore delimiters. Handles that are exactly an
# emitted token ("@ping"/"@mass") are reserved so token text is never
# extended, but longer handles merely starting with those letters
# ("@pingpong") are still masked. A trailing underscore is left as a Markdown
# delimiter instead of being swallowed, and separator-free chains
# ("@alice@bob") are consumed as one mention so the second handle cannot hide
# behind the first.
# Handles accept Unicode letters/digits (``[\w]``), so Cyrillic/Greek/
# small-cap look-alikes (``@аlice``, ``@ɴame``) mask like ASCII handles; ASCII
# handles are unaffected, as are the trailing-underscore and chain rules.
_TWITTER_HANDLE = rf"{_AT_RULE_PREFIX}(?!(?i:ping|mass)(?![^\W_]))[\w]*[^\W_](?:@[\w]+)*(?![^\W_])"


def _twitter_rules() -> list[Rule]:
    return [Rule("twitter_handle", _TWITTER_HANDLE, USER_MENTION_TOKEN)]


class TwitterCleaner(TextCleaner):
    """Twitter/X-aware cleaner for ``@handle`` references.

    Hashtags (#), cashtags ($), and shortened links are left to the shared
    link/emoji rules; hashtags and cashtags are deliberately preserved.
    """

    platform = "twitter"

    def _platform_rules(self) -> list[Rule]:
        return _twitter_rules()


# ---------------------------------------------------------------------------
# Auto (all platforms)
# ---------------------------------------------------------------------------


class AutoCleaner(TextCleaner):
    """Clean text with every platform rule block in one automatically ordered pass.

    Rule blocks are sorted by specificity: Discord angle markup and mass pings
    first, then Reddit ``u/``/``r/`` references, then Twitter/X bare ``@handle``
    references. This means overlapping text follows the most specific rule, e.g.
    ``<@123>`` becomes a Discord mention and ``@here`` becomes a mass ping rather
    than a Twitter handle.

    The cleaner does not need to detect a platform. Discord exclusions such as
    ``<id:...>``, timestamps, and slash commands are consumed by their protective
    rule before the Reddit or Twitter rules can see their contents.
    """

    platform = "auto"

    def _platform_rules(self) -> list[Rule]:
        return [*_discord_rules(), *_reddit_rules(), *_twitter_rules()]


_CANDIDATE_SCAN_CLEANER_TYPES.extend((DiscordCleaner, RedditCleaner, TwitterCleaner, AutoCleaner))


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

_PLATFORMS: dict[str, type[TextCleaner]] = {
    "generic": TextCleaner,
    "auto": AutoCleaner,
    "all": AutoCleaner,
    "discord": DiscordCleaner,
    "reddit": RedditCleaner,
    "twitter": TwitterCleaner,
    "x": TwitterCleaner,
}


def get_cleaner(platform: str = "generic") -> TextCleaner:
    """Build a cleaner for a platform name (including ``auto`` for all platforms)."""
    try:
        cleaner_class = _PLATFORMS[platform.lower()]
    except KeyError:
        supported = ", ".join(sorted(_PLATFORMS))
        raise ValueError(f"Unknown cleaner platform {platform!r}. Supported platforms: {supported}") from None
    return cleaner_class()


_CLEANER_CACHE: dict[str, TextCleaner] = {}


def _cached_cleaner(platform: str) -> TextCleaner:
    key = platform.lower()
    cleaner = _CLEANER_CACHE.get(key)
    if cleaner is None:
        cleaner = get_cleaner(platform)
        _CLEANER_CACHE[key] = cleaner
    return cleaner


def clean_text(text: str, platform: str = "generic") -> str:
    """Clean ``text`` with a cached cleaner for ``platform``."""
    return _cached_cleaner(platform).clean(text)


def clean_auto(text: str) -> str:
    """Clean ``text`` with all platform rule blocks in automatic order."""
    return _cached_cleaner("auto").clean(text)


def clean_discord(text: str) -> str:
    """Clean ``text`` with the Discord rule block."""
    return _cached_cleaner("discord").clean(text)


def clean_reddit(text: str) -> str:
    """Clean ``text`` with the Reddit rule block."""
    return _cached_cleaner("reddit").clean(text)


def clean_twitter(text: str) -> str:
    """Clean ``text`` with the Twitter/X rule block."""
    return _cached_cleaner("twitter").clean(text)


__all__ = [
    "AutoCleaner",
    "DiscordCleaner",
    "RedditCleaner",
    "TwitterCleaner",
    "clean_auto",
    "clean_discord",
    "clean_reddit",
    "clean_text",
    "clean_twitter",
    "get_cleaner",
]
