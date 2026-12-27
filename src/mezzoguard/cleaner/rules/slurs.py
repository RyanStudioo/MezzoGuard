"""Built-in slur detection and masking patterns."""

from __future__ import annotations

from typing import Literal

from .core import RuleSet
from .tokens import SLUR_LOW_TOKEN, SLUR_SEVERE_TOKEN, SLUR_TOKEN

# Slur / bypass checks. These patterns are shared with the corpus cleaning
# rules, so they deliberately cover leetspeak, letter spacing, and invisible
# separator bypasses while excluding the adjacent benign words that the
# patterns were designed to leave alone.
SLUR_PATTERNS: dict[str, str] = {
    "n-word": (
        r"\bn(?:"
        r"[ ._\-\u00ad\u200b-\u200f\u2060-\u2064\ufe00-\ufe0f]?"
        r"[i1!|l@y9]"
        r"[ ._\-\u00ad\u200b-\u200f\u2060-\u2064\ufe00-\ufe0f]?"
        r"[gqb69h]"
        r"[ ._\-\u00ad\u200b-\u200f\u2060-\u2064\ufe00-\ufe0f]?"
        r"[gqb69h]?"
        r"[ ._\-\u00ad\u200b-\u200f\u2060-\u2064\ufe00-\ufe0f]?"
        r"[a4@3e9u]?(?:r{1,2}s?|[hz])?s?"
        r"|[ ._\-\u00ad\u200b-\u200f\u2060-\u2064\ufe00-\ufe0f]?g{1,2}"
        r"[ ._\-\u00ad\u200b-\u200f\u2060-\u2064\ufe00-\ufe0f]?"
        r"[4@a]s?"
        r"|ig[ ._\-\u00ad\u200b-\u200f\u2060-\u2064\ufe00-\ufe0f]?lets?"
        r"|[i1!|l@y9][\u00ad\u200b-\u200f\u2060-\u2064\ufe00-\ufe0f]+"
        r"[a4@3e9u]?(?:r{1,2}s?|[hz])?s?"
        r")\b"
    ),
    "r-slur": (
        r"\b(?:r[ ._-]?(?:[3e@][ ._-]?)?[t7]ard|[t7]ard|libtard|fu?cktard|"
        r"dip?tard|mongtard)s?(?:ed)?\b|"
        r"\b(?:retar[ ._-]?ded|retardism|retardedness)\b"
    ),
    "f-slur": r"\b(?:f|ph)[a4@3e]?g{1,2}(?:[o0ei3][t7])?s?\b|\bfggt\b",
    "schizo": r"\b(?:[s5][ck]h[1i!]t?[zs]|[s5]k[1i!]t?z|sh[1i!]z)[o0]?s?\b",
    "tranny": r"\btr[a4@]n(?:n{0,2}[y4]s?|n?[i1][3e]s?|y)\b",
    "midget": r"\bm[1i]dg[3ei]ts?\b",
    "chink": r"\bch[1i!]n[ck]s?\b|\bch[1i!]nk[1i]?[sy]?\b|\bchinam[a4@]ns?\b",
}
# Severity tiers are a policy layer on top of the original flat preset.
#
# Tier 1 (low): the requested terms ``bitch``, ``dyke``, ``schizo``, and
# ``midget``. Tier 2 (severe): the requested n-word, r-slur, f-slur,
# tranny/trannie, and chink/ching chong/chigga families.
LOW_SLUR_PATTERNS: dict[str, str] = {
    "bitch": r"\bb[1i!]tch(?:es|y|ing|ed)?\b",
    "dyke": r"\bd[1y]k[3e](?:s|y)?\b",
    "schizo": SLUR_PATTERNS["schizo"],
    "midget": SLUR_PATTERNS["midget"],
}

SEVERE_SLUR_PATTERNS: dict[str, str] = {
    "n-word": SLUR_PATTERNS["n-word"],
    "r-slur": SLUR_PATTERNS["r-slur"],
    "f-slur": SLUR_PATTERNS["f-slur"],
    "tranny": SLUR_PATTERNS["tranny"],
    "chink": SLUR_PATTERNS["chink"],
    "ching-chong": r"\bch[1i!]ng[ _-]?ch[o0]ngs?\b",
    "chigga": r"\bch[1i!]gg[a4@]s?\b",
}

SLUR_RULESET = RuleSet({SLUR_TOKEN: tuple(SLUR_PATTERNS.values())})
SLUR_TIER_1_RULESET = RuleSet({SLUR_LOW_TOKEN: tuple(LOW_SLUR_PATTERNS.values())})
SLUR_TIER_2_RULESET = RuleSet({SLUR_SEVERE_TOKEN: tuple(SEVERE_SLUR_PATTERNS.values())})
SLUR_TIER_RULESET = RuleSet(
    {
        SLUR_LOW_TOKEN: tuple(LOW_SLUR_PATTERNS.values()),
        SLUR_SEVERE_TOKEN: tuple(SEVERE_SLUR_PATTERNS.values()),
    }
)
SLUR_TIERS: dict[str, RuleSet] = {
    "low": SLUR_TIER_1_RULESET,
    "severe": SLUR_TIER_2_RULESET,
}
SLUR_TIER_ORDER: tuple[str, ...] = ("low", "severe")


def slur_ruleset(min_tier: Literal["low", "high"] = "low") -> RuleSet:
    """Select the built-in tiered slur ruleset starting at ``min_tier``.

    ``min_tier="low"`` returns both the low and severe tiers; ``min_tier="high"``
    returns only the severe tier. The result is suitable for
    ``TextCleaner(ruleset=...)``, including
    ``TextCleaner(ruleset=..., mask_ruleset=True)`` for masking.
    """
    if min_tier == "low":
        return SLUR_TIER_RULESET
    if min_tier == "high":
        return SLUR_TIER_2_RULESET
    raise ValueError(f"unknown slur tier {min_tier!r}; expected 'low' or 'high'")


__all__ = [
    "LOW_SLUR_PATTERNS",
    "SEVERE_SLUR_PATTERNS",
    "SLUR_PATTERNS",
    "SLUR_RULESET",
    "SLUR_TIER_1_RULESET",
    "SLUR_TIER_2_RULESET",
    "SLUR_TIER_ORDER",
    "SLUR_TIER_RULESET",
    "SLUR_TIERS",
    "slur_ruleset",
]
