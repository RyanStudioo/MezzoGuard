"""Built-in slur detection and masking patterns."""

from __future__ import annotations

import re
from typing import Literal

from .core import RuleSet
from .tokens import SLUR_LOW_TOKEN, SLUR_SEVERE_TOKEN, SLUR_TOKEN

# Slur / bypass checks. These patterns are shared with the corpus cleaning
# rules, so they deliberately cover leetspeak, letter spacing, repeated
# letters, punctuation/symbol/emoji separators, and invisible separator
# bypasses while excluding the adjacent benign words that the patterns were
# designed to leave alone.
#
# ``_SEP`` is any run of characters allowed between letters: everything that
# is not a word character (so spaces, all visible punctuation/symbols,
# emoji, private-use/surrogate-adjacent separators, invisible format and
# variation-selector characters) or an underscore (a Markdown delimiter that
# ``\w`` would otherwise treat as part of the word). ``_B0`` / ``_B1`` are
# word boundaries that treat ``_`` as a delimiter (unlike ``\b``, which
# counts it as a word character), so ``_nigger_`` and ``__nigger__`` are
# still caught while letter/digit neighbours keep blocking the match.
_SEP = r"(?:[^\w\n]|_)*"
# Boundaries also allow slurs fused to digits (``nigger123``) and camelCase
# joins (``helloNiggerWorld``: lowercase→uppercase transition on both sides)
# while still rejecting letter neighbours such as ``snigger``/``niggardly``.
_B0 = r"(?:(?<![^\W_])|(?<=\d)|(?-i:(?<=[a-z])(?=[A-Z])))"
_B1 = r"(?:(?![^\W_])|(?=\d)|(?-i:(?<=[a-z])(?=[A-Z])))"
_INVISIBLE_RUN = r"[\u00ad\u200b-\u200f\u2060-\u2064\ufe00-\ufe0f]+"
# Optional separated plural ``s``. Grouped so a trailing separator with no
# ``s`` after it (e.g. the closing ``_`` in ``_nigger_``) is not consumed into
# the match.
_SEP_S = "(?:" + _SEP + r"s)?"
# Optional tail shared by the n-word branches: an ``r``/``z``/``h`` ending
# (each optionally separated) plus an optional plural ``s``.
_N_WORD_END = "(?:" + _SEP + r"r{1,2}" + _SEP_S + r"|" + _SEP + r"[hz])?" + _SEP_S


def _seq(char_class: str) -> str:
    """One or more ``char_class`` characters, separators allowed between repeats."""
    return rf"{char_class}(?:{_SEP}{char_class})*"


# Slur skeletons use tight consonant/vowel slots so ordinary words do not
# collide: a single consonant in the ``g`` slot must be g/6/9 (``fag``,
# ``fag``-likes); q/b/h/8 need at least a second consonant (``faqqot``,
# ``nibba``); words such as ``FAQ``, ``Feb``, ``nib`` and ``neighbor`` no
# longer match. The e/3/€ vowel substitution in the n-word is a separate
# branch requiring a doubled consonant (``n3gger``/``n€gger``), leaving
# ``neg`` alone. ``niger``/``nigh`` are whitelisted benign words.
_I_SLOT_STD = _seq("[i1!|l@y9*#/$]")
_I_SLOT_E = r"[3e€]"
_I_SLOT_ALL = rf"(?:{_I_SLOT_STD}|{_I_SLOT_E})"
_CONS_CLASS = "[gqb69h8]"
_G_SLOT = rf"(?:[g69](?:{_SEP}{_CONS_CLASS})*|[qbh8](?:{_SEP}{_CONS_CLASS})+)"
_G_SLOT_DOUBLE = rf"{_CONS_CLASS}(?:{_SEP}{_CONS_CLASS})+"
# Raw ``\x`` escapes keep the whitelist guard literal (it is not expanded with
# confusable glyphs by ``_with_confusables``). ``nigh`` is whitelisted only as
# a standalone word / inflected form; ``nigha`` still matches as a slur.
_BENIGN_N_WORD_GUARD = (
    r"(?!"
    r"\x6e\x69\x67\x65\x72"  # niger (country/name)
    r"|\x6e\x69\x67\x68(?:\x73|\x65\x72)?(?![^\W_]|(?-i:[\x41-\x5a]))"
    r")"
)

_TARD = "[t7]" + _SEP + "a" + _SEP + "r" + _SEP + "d+"

# Look-alike characters people substitute for Latin letters (Cyrillic/Greek
# homoglyphs, small-cap IPA letters, Cherokee/Armenian look-alikes, symbol
# forms, and a few non-ASCII digits). ``_with_confusables`` expands every
# literal letter in a pattern — and every letter inside a character class —
# with these alternatives, so ``nіgger`` (Cyrillic і), ``fаggot`` (Cyrillic а)
# and ``ɴɪɢɢᴇʀ`` (small caps) match the same patterns as their ASCII forms.
# General text is never transliterated: legitimate Cyrillic/Greek prose is
# untouched, only the slur patterns accept the extra glyphs. Forms that NFKC
# already folds (math alphanumeric, enclosed letters, ligatures, fullwidth,
# modifier/superscript letters, roman numerals) need no entries here.
_CONFUSABLES: dict[str, str] = {
    "a": "аαɑæᴀᎪա",
    "b": "вʙß",
    "c": "сϲςƈᴄ",
    "d": "ԁɗᴅ",
    "e": "еεєɇᴇᎬℯə",
    "f": "ƒꜰ",
    "g": "ɡցɢℊ",
    "h": "һħʜ",
    "i": "іιɪӏıᎢ",
    "j": "јʝɉᴊ",
    "k": "кκᴋƙ",
    "l": "ӏӀƖʟ1",
    "m": "мᴍɱ",
    "n": "пոɴπ",
    "o": "оοօᴏᎾ",
    "p": "рρᴘƥ",
    "q": "ϙ",
    "r": "гɾʀя",
    "s": "ѕʂſꜱᏍ",
    "t": "тτƬᴛ",
    "u": "υµμᴜ",
    "v": "ѵνᴠƲ",
    "w": "ѡωԝʍ",
    "x": "хχ×",
    "y": "уυʏγ",
    "z": "ʒζᴢʐ",
    "1": "١۱१",
    "9": "٩۹९",
}

# Systematic single-character look-alikes derived from Unicode UTS #39
# ``confusables.txt`` (characters whose skeleton is a single ASCII letter,
# excluding characters NFKC already folds and control/format/unassigned
# code points), plus manual additions UTS #39 omits (Greek beta/lambda/eta/
# phi/sigma/omega, currency and math symbols, Cherokee lowercase, regional
# indicator letters, and negative circled/squared letters). Kept separate so
# ``_CONFUSABLES`` above stays the small hand-curated core.
_UNICODE_CONFUSABLES: dict[str, str] = {
    "a": ("\u0391\u03bb\u0410\u15c5\u237a\ua4ee\uab64\uab7a\U000102a0\U00016f40\U0001f150\U0001f170\U0001f1e6"),
    "b": (
        "\u0184\u0392\u03b2\u0412\u042c\u07d5\u13cf\u13f4\u1472\u15af\u15f7\u2c82\ua4d0\ua557\ua7b4"
        "\U00010282\U000102a1\U00010301\U0001031c\U0001d207\U0001f151\U0001f171\U0001f1e7"
    ),
    "c": (
        "\xa2\xa9\u0421\u1004\u105a\u13df\u1c83\u2ca4\u2ca5\ua4da\uabaf\U000102a2\U00010302"
        "\U00010415\U0001043d\U0001051b\U000118e9\U000118f2\U0001d134\U0001f152\U0001f172\U0001f1e8"
        "\U0001f74c"
    ),
    "d": ("\u13a0\u13e7\u146f\u15de\u15ea\ua4d2\ua4d3\U0001018b\U0001f153\U0001f173\U0001f1e9"),
    "e": (
        "\u0395\u0415\u04bd\u20ac\u212e\u22ff\u2d39\ua4f0\ua5cb\uab32\uab7c\U00010286\U000118a6"
        "\U000118ae\U0001f154\U0001f174\U0001f1ea"
    ),
    "f": (
        "\u0284\u03dc\u0584\u07d3\u15b4\u1e9d\ua4dd\ua798\ua799\uab35\U0001017e\U00010287\U000102a5"
        "\U00010525\U000118a2\U000118c2\U0001d213\U0001f155\U0001f175\U0001f1eb"
    ),
    "g": ("\u018d\u050c\u13c0\u13f3\u1d83\ua4d6\U0001f156\U0001f176\U0001f1ec"),
    "h": ("\u0397\u041d\u04ba\u0570\u10b9\u13bb\u13c2\u157c\u2c8e\ua4e7\U000102cf\U0001f157\U0001f177\U0001f1ed"),
    "i": ("\xa1\u0269\u0582\u13a5\u2373\u2c93\ua647\uab75\U000118c3\U0001f158\U0001f178\U0001f1ee"),
    "j": ("\u0237\u037f\u03f3\u0408\u0575\u13ab\u148d\ua4d9\ua7b2\U0001f159\U0001f179\U0001f1ef"),
    "k": ("\u039a\u041a\u13e6\u16d5\u2c94\ua4d7\U00010518\U0001f15a\U0001f17a\U0001f1f0"),
    "l": (
        "\xa3\u01c0\u0399\u0406\u05c0\u05d5\u05df\u0627\u0661\u06f1\u07ca\u0964\u104a\u13de\u14aa"
        "\u16c1\u16d0\u21bf\u2223\u23fd\u2502\u2503\u2c92\u2cd0\u2d4a\u2d4f\ua4e1\ua4f2\ua56f\ua781"
        "\ua7ae\ua7fe\ua830\ua8ce\uaa5d\U0001028a\U00010309\U00010320\U0001041b\U0001050e\U00010526"
        "\U00010926\U00010c3e\U00010ca5\U00010cfa\U00011047\U000110c0\U00011141\U000111c5\U000113d4"
        "\U0001144b\U000115c5\U00011641\U000118a3\U000118b2\U00011c41\U00016d63\U00016f16\U00016f28"
        "\U0001d100\U0001d22a\U0001d377\U0001e141\U0001e8c7\U0001ed01\U0001f15b\U0001f17b\U0001f1f1"
    ),
    "m": (
        "\u039c\u03fa\u041c\u13b7\u15f0\u16d6\u2c98\ua4df\U000102b0\U00010311\U00010c21\U0001f15c\U0001f17c\U0001f1f2"
    ),
    "n": ("\u039d\u03b7\u057c\u2c9a\ua4e0\U00010513\U00011abe\U0001f15d\U0001f17d\U0001f1f3"),
    "o": (
        "\u039f\u03c3\u03c6\u03ed\u041e\u0555\u05e1\u0647\u0665\u06be\u06c1\u06d5\u06f5\u07c0\u07cb"
        "\u0840\u0966\u09e6\u0a66\u0ae6\u0b20\u0b66\u0be6\u0c02\u0c66\u0c82\u0ce6\u0d02\u0d20\u0d66"
        "\u0d82\u0e50\u0ed0\u101d\u1040\u10ff\u110b\u11bc\u12d0\u17e0\u1a45\u1a80\u1a90\u1bea\u1c82"
        "\u1cbf\u1d11\u221e\u2c9e\u2c9f\u2d54\u3007\ua4f3\uab3d\uab8e\U00010292\U000102ab\U0001030f"
        "\U00010404\U0001042c\U000104c2\U000104ea\U00010516\U0001092c\U00010c17\U00010d07\U00011124"
        "\U00011302\U000114d0\U000118b5\U000118c8\U000118d7\U000118e0\U00016ae9\U0001e140\U0001e2f0"
        "\U0001f15e\U0001f17e\U0001f1f4"
    ),
    "p": (
        "\xfe\u01bf\u03a1\u03f8\u0420\u13e2\u146d\u2374\u2ca2\u2ca3\u2cce\u2ccf\ua4d1\U00010295"
        "\U0001f15f\U0001f17f\U0001f1f5"
    ),
    "q": ("\u051a\u051b\u0563\u0566\u2d55\U0001f160\U0001f180\U0001f1f6"),
    "r": (
        "\u01a6\u024c\u13a1\u13d2\u1587\u1d26\u2c85\ua4e3\uab47\uab48\uab71\uab81\U000104b4"
        "\U00016a19\U00016f35\U0001d216\U0001f161\U0001f181\U0001f1f7"
    ),
    "s": (
        "\u01bd\u03c3\u0405\u054f\u0d1f\u10bd\u10fd\u13d5\u13da\u1cbd\ua4e2\ua576\uabaa\U00010296"
        "\U00010420\U00010448\U000118c1\U00016ad6\U00016f3a\U0001f162\U0001f182\U0001f1f8"
    ),
    "t": (
        "\u03a4\u0422\u07e0\u13a2\u22a4\u27d9\u2ca6\u3112\u4e05\ua4d4\ua50b\U00010297\U000102b1"
        "\U00010315\U000118bc\U00016f0a\U0001d373\U0001f163\U0001f183\U0001f1f9\U0001f768"
    ),
    "u": (
        "\u028b\u054d\u057d\u1200\u144c\u222a\u22c3\ua4f4\ua79f\uab4e\uab52\U000104ce\U000104f6"
        "\U000118b8\U000118d8\U00016f42\U0001f164\U0001f184\U0001f1fa"
    ),
    "v": (
        "\u0474\u05d8\u0667\u06f7\u13d9\u142f\u2228\u22c1\u2d38\ua4e6\ua6df\uaba9\U0001051d"
        "\U00010c1f\U00011706\U000118a0\U000118c0\U00016f08\U0001d20d\U0001e145\U0001f165\U0001f185"
        "\U0001f1fb"
    ),
    "w": (
        "\u026f\u0448\u051c\u0561\u13b3\u13d4\u1d21\u29e2\u2cbd\ua4ea\ua7fa\uab83\uaba4\U0001170a"
        "\U0001170e\U0001170f\U000118e6\U000118ef\U0001d20c\U0001f166\U0001f186\U0001f1fc"
    ),
    "x": (
        "\u03a7\u0425\u1541\u157d\u166d\u166e\u16b7\u1763\u1bec\u1cf5\u2573\u292b\u292c\u2a2f\u2cac"
        "\u2d5d\ua4eb\ua7b3\U00010290\U000102b4\U00010317\U00010322\U00010527\U00010c13\U00010c82"
        "\U00010cc2\U00010cfc\U000118ec\U0001f167\U0001f187\U0001f1fd"
    ),
    "y": (
        "\xa5\u0263\u03a5\u0423\u04ae\u04af\u07cc\u10e7\u13a9\u13bd\u1d8c\u1eff\u2ca8\u2ca9\u311a"
        "\u4e2b\ua4ec\uab5a\U000102b2\U00010c20\U000118a4\U000118c4\U000118dc\U00016f43\U0001f168"
        "\U0001f188\U0001f1fe"
    ),
    "z": (
        "\u0396\u10cd\u13c3\u2c6b\u2c6c\u2c8c\u2c8d\u2d2d\ua4dc\ua6c9\uab93\U000102f5\U00010507"
        "\U000118a9\U000118e5\U00011abc\U0001f169\U0001f189\U0001f1ff"
    ),
}

for _letter, _extra in _UNICODE_CONFUSABLES.items():
    _CONFUSABLES[_letter] = _CONFUSABLES.get(_letter, "") + _extra
del _letter, _extra

# Common multi-character substitutions ("rn" for "m", "cl" for "d").
_DIGRAPHS: dict[str, tuple[str, ...]] = {"m": ("rn",), "d": ("cl",)}


def _letter_atom(char: str) -> str:
    extras = _CONFUSABLES.get(char.lower())
    if not extras:
        return char
    return f"[{char}{''.join(re.escape(extra) for extra in extras)}]"


def _with_confusables(pattern: str, *, digraphs: bool = True) -> str:
    """Expand ASCII letters in ``pattern`` with their look-alike alternatives.

    Letters outside a class become a class containing the letter plus its
    confusables; letters inside a positive class gain their confusables
    inline. Negated classes and escape sequences are copied unchanged, and
    nothing is inserted immediately before a ``-`` so existing ranges (only
    ``\\uXXXX-\\uXXXX`` ranges occur in these patterns) stay intact.
    """

    def _escape_end(start: int) -> int:
        if start + 1 >= len(pattern):
            return len(pattern)
        kind = pattern[start + 1]
        if kind == "u":
            return min(len(pattern), start + 6)
        if kind == "U":
            return min(len(pattern), start + 10)
        if kind == "x":
            return min(len(pattern), start + 4)
        return start + 2

    out: list[str] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            end = _escape_end(index)
            out.append(pattern[index:end])
            index = end
            continue
        if char == "(" and index + 1 < len(pattern) and pattern[index + 1] == "?":
            # Copy inline flag groups (``(?-i:``, ``(?i:``) verbatim so flag
            # letters are not mistaken for pattern letters.
            probe = index + 2
            while probe < len(pattern) and pattern[probe] in "aiLmsux-":
                probe += 1
            if probe > index + 2 and probe < len(pattern) and pattern[probe] in ":)":
                out.append(pattern[index : probe + 1])
                index = probe + 1
                continue
        if char == "[":
            negated = index + 1 < len(pattern) and pattern[index + 1] == "^"
            out.append(char)
            index += 1
            if negated:
                out.append("^")
                index += 1
            if index < len(pattern) and pattern[index] == "]":
                out.append("]")
                index += 1
            while index < len(pattern) and pattern[index] != "]":
                inner = pattern[index]
                if inner == "\\":
                    end = _escape_end(index)
                    out.append(pattern[index:end])
                    index = end
                    continue
                out.append(inner)
                index += 1
                if not negated and inner.isascii() and inner.isalnum():
                    extras = _CONFUSABLES.get(inner.lower())
                    if extras and not (index < len(pattern) and pattern[index] == "-"):
                        out.append("".join(re.escape(extra) for extra in extras))
            if index < len(pattern):
                out.append("]")
                index += 1
            continue
        if char.isascii() and char.isalpha():
            atom = _letter_atom(char)
            char_digraphs = _DIGRAPHS.get(char.lower()) if digraphs else None
            if char_digraphs:
                alternatives = [atom]
                for digraph in char_digraphs:
                    alternatives.append(_SEP.join(_letter_atom(part) for part in digraph))
                out.append("(?:" + "|".join(alternatives) + ")")
            else:
                out.append(atom)
            index += 1
            continue
        out.append(char)
        index += 1
    return "".join(out)


SLUR_PATTERNS: dict[str, str] = {
    "n-word": (
        _B0
        + _BENIGN_N_WORD_GUARD
        + "(?:n(?:"
        + _SEP
        + _I_SLOT_STD
        + _SEP
        + _G_SLOT
        + _SEP
        + r"[a4@3e9uo]?"
        + _N_WORD_END
        + "|"
        + _SEP
        + _I_SLOT_E
        + _SEP
        + _G_SLOT_DOUBLE
        + _SEP
        + r"[a4@3e9uo]?"
        + _N_WORD_END
        + "|"
        + _SEP
        + _seq("g")
        + _SEP
        + r"[4@a]"
        + _SEP_S
        + r"|i"
        + _SEP
        + r"g"
        + _SEP
        + r"lets?"
        + "|"
        + _I_SLOT_ALL
        + _INVISIBLE_RUN
        + _SEP
        + r"[a4@3e9uo]?"
        + _N_WORD_END
        + ")|"
        # Upside-down/reversed n-word: ɹǝ66ıu (r e g g i n with inverted glyphs).
        + r"\u0279"
        + _SEP
        + r"\u01dd"
        + _SEP
        + r"[6\u0183]"
        + _SEP
        + r"[6\u0183]"
        + _SEP
        + r"[\u0131\u1d09]"
        + _SEP
        + r"\u0075"
        + ")"
        + _B1
    ),
    "r-slur": (
        _B0
        + "(?:"
        + "r"
        + _SEP
        + "(?:[3e@]"
        + _SEP
        + ")?"
        + _SEP
        + _TARD
        + "|"
        + _TARD
        + "|l"
        + _SEP
        + "i"
        + _SEP
        + "b"
        + _SEP
        + _TARD
        + "|f"
        + _SEP
        + "u?"
        + _SEP
        + "c"
        + _SEP
        + "k"
        + _SEP
        + _TARD
        + "|d"
        + _SEP
        + "i"
        + _SEP
        + "p?"
        + _SEP
        + _TARD
        + "|m"
        + _SEP
        + "o"
        + _SEP
        + "n"
        + _SEP
        + "g"
        + _SEP
        + _TARD
        + ")"
        + _SEP_S
        + r"(?:"
        + _SEP
        + "e"
        + _SEP
        + r"d+)?"
        + _B1
        + "|"
        + _B0
        + "(?:r"
        + _SEP
        + "e"
        + _SEP
        + "t"
        + _SEP
        + "a"
        + _SEP
        + "r"
        + _SEP
        + "d"
        + _SEP
        + "e"
        + _SEP
        + "d"
        + "|r"
        + _SEP
        + "e"
        + _SEP
        + "t"
        + _SEP
        + "a"
        + _SEP
        + "r"
        + _SEP
        + "d"
        + _SEP
        + "i"
        + _SEP
        + "s"
        + _SEP
        + "m"
        + "|r"
        + _SEP
        + "e"
        + _SEP
        + "t"
        + _SEP
        + "a"
        + _SEP
        + "r"
        + _SEP
        + "d"
        + _SEP
        + "e"
        + _SEP
        + "d"
        + _SEP
        + "n"
        + _SEP
        + "e"
        + _SEP
        + "s"
        + _SEP
        + "s"
        + ")"
        + _B1
    ),
    "f-slur": (
        _B0
        + "(?:"
        + _seq("f")
        + "|p"
        + _SEP
        + "h)"
        + _SEP
        + r"[a4@3e]?"
        + _SEP
        + _G_SLOT
        + "(?:"
        + _SEP
        + r"[o0ei3]"
        + _SEP
        + r"[t7])?"
        + _SEP_S
        + _B1
        + "|"
        + _B0
        + _seq("f")
        + _SEP
        + _seq("g")
        + _SEP
        + "t"
        + _B1
    ),
    "schizo": (
        _B0
        + "(?:"
        + _seq("[s5]")
        + _SEP
        + "[ck]"
        + _SEP
        + "h"
        + _SEP
        + "[1i!*#/$](?:"
        + _SEP
        + "t)?"
        + _SEP
        + "[zs]"
        + _SEP
        + "[o0]*"
        + _SEP_S
        + "|"
        + _seq("[s5]")
        + _SEP
        + "k"
        + _SEP
        + "[1i!*#/$](?:"
        + _SEP
        + "t)?"
        + _SEP
        + "z"
        + _SEP
        + "[o0]*"
        + _SEP_S
        + "|s"
        + _SEP
        + "h"
        + _SEP
        + "[1i!*#/$]"
        + _SEP
        + "z"
        + _SEP
        + "[o0]*"
        + _SEP_S
        + ")"
        + _B1
    ),
    "tranny": (
        _B0
        + "t"
        + _SEP
        + "r"
        + _SEP
        + "[a4@]"
        + _SEP
        + "n"
        + _SEP
        + "(?:n*"
        + _SEP
        + r"[y4]+"
        + _SEP_S
        + r"|n?"
        + _SEP
        + "[i1!*#/$]"
        + _SEP
        + "[3e]"
        + _SEP_S
        + r")"
        + _B1
    ),
    "midget": (
        _B0 + "m" + _SEP + "[1i!|@*#/$]" + _SEP + "d" + _SEP + "g" + _SEP + "[3ei@]" + _SEP + "[t7]" + _SEP_S + _B1
    ),
    "chink": (
        _B0
        + "c"
        + _SEP
        + "l?"
        + _SEP
        + "h"
        + _SEP
        + "[1i!*#/$]"
        + _SEP
        + "n"
        + _SEP
        + "[ck]"
        + _SEP_S
        + _B1
        + "|"
        + _B0
        + "c"
        + _SEP
        + "l?"
        + _SEP
        + "h"
        + _SEP
        + "[1i!*#/$]"
        + _SEP
        + "n"
        + _SEP
        + "k(?:"
        + _SEP
        + r"[1i])?"
        + r"(?:"
        + _SEP
        + r"[sy])?"
        + _B1
        + "|"
        + _B0
        + "c"
        + _SEP
        + "l?"
        + _SEP
        + "h"
        + _SEP
        + "[1i!*#/$]"
        + _SEP
        + "n"
        + _SEP
        + "a"
        + _SEP
        + "m"
        + _SEP
        + "[a4@3e]"
        + _SEP
        + "n"
        + _SEP_S
        + _B1
    ),
}

SLUR_PATTERNS = {name: _with_confusables(pattern) for name, pattern in SLUR_PATTERNS.items()}

# Severity tiers are a policy layer on top of the original flat preset.
#
# Tier 1 (low): the requested terms ``bitch``, ``dyke``, ``schizo``, and
# ``midget``. Tier 2 (severe): the requested n-word, r-slur, f-slur,
# tranny/trannie, and chink/ching chong/chigga families.
LOW_SLUR_PATTERNS: dict[str, str] = {
    "bitch": (
        _B0
        + "b"
        + _SEP
        + _seq("[1i!|@*#/$]")
        + _SEP
        + "t+"
        + _SEP
        + "c+"
        + _SEP
        + "h+(?:"
        + _SEP
        + "(?:e"
        + _SEP
        + "s|y|i"
        + _SEP
        + "n"
        + _SEP
        + "g|e"
        + _SEP
        + "d))?"
        + _B1
    ),
    "dyke": _B0 + "d" + _SEP + "[1y|]" + _SEP + "k+" + _SEP + "[3e](?:" + _SEP + "[sy])?" + _B1,
    "schizo": SLUR_PATTERNS["schizo"],
    "midget": SLUR_PATTERNS["midget"],
}

SEVERE_SLUR_PATTERNS: dict[str, str] = {
    "n-word": SLUR_PATTERNS["n-word"],
    "r-slur": SLUR_PATTERNS["r-slur"],
    "f-slur": SLUR_PATTERNS["f-slur"],
    "tranny": SLUR_PATTERNS["tranny"],
    "chink": SLUR_PATTERNS["chink"],
    "ching-chong": (
        _B0
        + "c"
        + _SEP
        + "l?"
        + _SEP
        + "h"
        + _SEP
        + "[1i!*#/$]"
        + _SEP
        + "n"
        + _SEP
        + "g"
        + _SEP
        + "c"
        + _SEP
        + "h"
        + _SEP
        + "[o0]"
        + _SEP
        + "n"
        + _SEP
        + "g"
        + _SEP_S
        + _B1
    ),
    "chigga": _B0 + "c" + _SEP + "h" + _SEP + "[1i!*#/$]" + _SEP + _seq("g") + _SEP + "[a4@3e]" + _SEP_S + _B1,
}

# The tier-only patterns were not part of the dict transformed above.
for _name in ("bitch", "dyke"):
    LOW_SLUR_PATTERNS[_name] = _with_confusables(LOW_SLUR_PATTERNS[_name])
for _name in ("ching-chong", "chigga"):
    SEVERE_SLUR_PATTERNS[_name] = _with_confusables(SEVERE_SLUR_PATTERNS[_name])
del _name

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
