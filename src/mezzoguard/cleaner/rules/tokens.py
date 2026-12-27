"""Output tokens emitted by the text cleaner."""

from __future__ import annotations

LINK_TOKEN = "[LINK]"
USER_MENTION_TOKEN = "@ping"
MASS_PING_TOKEN = "@mass"
CHANNEL_TOKEN = "#chat"
EMOJI_TOKEN = ":emoji:"
SLUR_TOKEN = "[slur]"
SLUR_LOW_TOKEN = "[slur:low]"
SLUR_SEVERE_TOKEN = "[slur:severe]"

MAX_TEXT_LENGTH = 4000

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
]
