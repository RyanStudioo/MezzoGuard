"""Rule definitions for the text cleaner.

Normalization, sanitization, and the ``TextCleaner`` pipeline stay in
:mod:`mezzoguard.cleaner.base`; the reusable tokens, rule primitives, and
platform-independent rule patterns live in this package.
"""

from .core import Replacement, Rule, RuleSet
from .links import (
    ANGLE_PREFIX,
    AUTOLINK_PATTERN,
    BARE_URL_PATTERN,
    EMAIL_PATTERN,
    SHORTCODE_PATTERN,
    replace_bare_url,
    replace_shortcode,
    trim_url_suffix,
)
from .markdown import MARKDOWN_LINK_PATTERN
from .slurs import (
    LOW_SLUR_PATTERNS,
    SEVERE_SLUR_PATTERNS,
    SLUR_PATTERNS,
    SLUR_RULESET,
    SLUR_TIER_1_RULESET,
    SLUR_TIER_2_RULESET,
    SLUR_TIER_ORDER,
    SLUR_TIER_RULESET,
    SLUR_TIERS,
    slur_ruleset,
)
from .tokens import (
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

__all__ = [
    "ANGLE_PREFIX",
    "AUTOLINK_PATTERN",
    "BARE_URL_PATTERN",
    "CHANNEL_TOKEN",
    "EMAIL_PATTERN",
    "EMOJI_TOKEN",
    "LINK_TOKEN",
    "LOW_SLUR_PATTERNS",
    "MARKDOWN_LINK_PATTERN",
    "MASS_PING_TOKEN",
    "MAX_TEXT_LENGTH",
    "Replacement",
    "Rule",
    "RuleSet",
    "SEVERE_SLUR_PATTERNS",
    "SHORTCODE_PATTERN",
    "SLUR_LOW_TOKEN",
    "SLUR_PATTERNS",
    "SLUR_RULESET",
    "SLUR_SEVERE_TOKEN",
    "SLUR_TIER_1_RULESET",
    "SLUR_TIER_2_RULESET",
    "SLUR_TIER_ORDER",
    "SLUR_TIER_RULESET",
    "SLUR_TIERS",
    "SLUR_TOKEN",
    "USER_MENTION_TOKEN",
    "replace_bare_url",
    "replace_shortcode",
    "slur_ruleset",
    "trim_url_suffix",
]
