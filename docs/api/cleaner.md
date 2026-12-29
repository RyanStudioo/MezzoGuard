---
layout: page
title: Cleaner API
---

Reference for `mezzoguard.cleaner` — text normalization and platform masking.
Guide: [Text Cleaner]({{ '/text-cleaner/' | relative_url }}).

```python
from mezzoguard import AutoCleaner, DiscordCleaner, RedditCleaner, TextCleaner, TwitterCleaner
from mezzoguard import clean_auto, clean_discord, clean_reddit, clean_text, clean_twitter
```

## Classes

Every cleaner exposes `clean` and `violates`/`violation_names`, plus a
`platform` class attribute and a `ruleset` attribute.

### TextCleaner

```python
TextCleaner(
    mask_slurs: bool = False,
    ruleset: RuleSet | Mapping[str, str | re.Pattern | Iterable[str | re.Pattern]] | None = None,
    mask_ruleset: bool = False,
)

TextCleaner.clean(text: str) -> str
TextCleaner.violates(text: str) -> bool
TextCleaner.violation_names(text: str) -> set[str]
TextCleaner.violation_tokens(text: str) -> set[str]
```

The platform-independent base: Unicode decomposition/NFKC normalization with
combining marks, variation selectors, and fillers stripped, removal of invisible
format characters, lone surrogates, unassigned code points, and non-whitespace
control characters,
whitespace collapse, and masking of explicit links (`scheme://`, `www.`, and
colon schemes such as `mailto:`), emails (including `mailto:`, Unicode, quoted,
IP-literal, and malformed/multi-`@` forms), autolinks, Markdown link
destinations, and unknown alphabetic emoji shortcodes. Bare scheme-less domains
are not masked; `DiscordCleaner` adds a special case for bare `discord.gg`
invites. With `mask_slurs=True`, seven slur/bypass
families (n-word, r-slur, f-slur, schizo, tranny, midget, chink) are also
replaced with `[slur]`. No mentions are masked.

`platform` is `"generic"`. `ruleset` defaults to `SLUR_RULESET` and is stored on
the object; a mapping is converted to a `RuleSet`. `mask_slurs=True` applies
the built-in `SLUR_RULESET` during `clean()`. `mask_ruleset=True` applies the
object's `ruleset` during `clean()`, replacing each match with its token key.
Both flags default to `False`, are inherited by all platform subclasses, and do
not enable each other. Without either flag, `ruleset` only affects
`violates()` / `violation_names()`.

`violates()` returns whether the raw text or its cleaner-normalized form matches
any rule (short-circuiting on the first hit). `violation_names()` (and its alias
`violation_tokens()`) returns all matching keys (replacement tokens). Both
check the full text without the 4,000-character cleaning cap and without
masking it; both raise `TypeError` for non-string input. Slur tier selection
lives in the ruleset add-on: pass `ruleset=slur_ruleset(...)` to set the
floor. Check raw rows, not the output of `clean()`.

A `RuleSet` compiles patterns once; string patterns are case-insensitive by
default (`ignore_case=False` is available), and precompiled `re.Pattern`
objects are used as-is. Keys are literal replacement tokens; values may be a
single pattern or an iterable of patterns that all map to that token.
`SLUR_RULESET` is the importable built-in flat preset mapping `[slur]` to the
seven original slur/bypass families. The severity-tiered presets are
`SLUR_TIER_1_RULESET` (token `[slur:low]`), `SLUR_TIER_2_RULESET` (token
`[slur:severe]`), and `SLUR_TIER_RULESET` (both tiers in one ruleset);
`SLUR_TIERS` maps `"low"` / `"severe"` to the tier rulesets. Pass
`SLUR_TIER_RULESET` with `mask_ruleset=True` to emit tier tokens during
cleaning.

### DiscordCleaner / RedditCleaner / TwitterCleaner

Subclasses that add one platform rule block each:

| Class | `platform` | Extra rules |
|-------|-----------|-------------|
| `DiscordCleaner` | `"discord"` | `@everyone`/`@here` → `@mass` (**exact text only** — case-insensitive after normalization; look-alikes like `@еveryone` and separator-split forms are deliberately not matched); `<@id>`, `<@!id>`, `<@&id>` → `@ping` (also `〈…〉`/`⟨…⟩` angle brackets); `<#id>` → `#chat`; custom/malformed emoji `<:name:id>` forms → `:emoji:`; timestamps, slash commands, and simple `<id:value>` markup preserved (unknown `<word:...>` constructs are not protected wholesale). |
| `RedditCleaner` | `"reddit"` | `u/name`, `/u/name` → `@ping`; `r/name`, `/r/name` → `#chat` (slash accepts `∕`/`⁄` look-alikes). |
| `TwitterCleaner` | `"twitter"` | `@handle` (any length; separator-free `@a@b` chains count as one) → `@ping`; hashtags and cashtags preserved. |

### AutoCleaner

```python
AutoCleaner().clean(text: str) -> str
```

`platform` is `"auto"`. Every platform rule block in one pass, ordered by
specificity: Discord → Reddit → Twitter. No platform detection needed.

## Convenience functions

```python
clean_text(text: str, platform: str = "generic") -> str   # build + run in one call
clean_auto(text: str) -> str
clean_discord(text: str) -> str
clean_reddit(text: str) -> str
clean_twitter(text: str) -> str

get_cleaner(platform: str = "generic") -> TextCleaner      # mezzoguard.cleaner import
```

`get_cleaner` accepts: `"generic"`, `"auto"`, `"all"`, `"discord"`,
`"reddit"`, `"twitter"`, `"x"` (case-insensitive). Unknown names raise
`ValueError` listing the supported platforms.

## Tokens

The five default synthetic output tokens, plus the opt-in flat and tiered slur
tokens, importable from the top level:

| Name | Value |
|------|-------|
| `LINK_TOKEN` | `"[LINK]"` |
| `SLUR_TOKEN` | `"[slur]"` |
| `SLUR_LOW_TOKEN` | `"[slur:low]"` |
| `SLUR_SEVERE_TOKEN` | `"[slur:severe]"` |
| `USER_MENTION_TOKEN` | `"@ping"` |
| `MASS_PING_TOKEN` | `"@mass"` |
| `CHANNEL_TOKEN` | `"#chat"` |
| `EMOJI_TOKEN` | `":emoji:"` |

## Constants

| Name | Value | Meaning |
|------|-------|---------|
| `MAX_TEXT_LENGTH` | `4000` | Input/output cap in code points. Input is capped before masking (at a safe boundary) and output after masking (without splitting tokens/emoji/delimiters). Import from `mezzoguard.cleaner`. |
| `KNOWN_SHORTCODES` | `frozenset[str]` | The bundled gemoji shortcode table; known shortcodes are preserved, unknown ones become `:emoji:`. Import from `mezzoguard.cleaner`. |

## RuleSet

```python
RuleSet(
    rules: Mapping[str, str | re.Pattern | Iterable[str | re.Pattern]] | Iterable[Rule] = (),
    *,
    ignore_case: bool = True,
)
# mezzoguard.cleaner / mezzoguard import

RuleSet.matches(text: str) -> bool
RuleSet.matching_names(text: str) -> set[str]
RuleSet.matching_tokens(text: str) -> set[str]
RuleSet.names: tuple[str, ...]
RuleSet.tokens: tuple[str, ...]
RuleSet.rules: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...]
```

Token-keyed regex rules for `TextCleaner.violates()` and optional masking by
`clean()`. Mapping keys are literal replacement tokens; each value is one
pattern or an iterable of patterns that all map to that token. Patterns are
compiled at construction time. `SLUR_RULESET` is the importable built-in flat preset
mapping `[slur]` to the seven families (n-word, r-slur, f-slur, schizo, tranny,
midget, chink) and is the default for `TextCleaner`. Severity-tiered presets:
`SLUR_TIER_1_RULESET` maps `[slur:low]` to `bitch`, `dyke`, `schizo`, and
`midget`; `SLUR_TIER_2_RULESET` maps `[slur:severe]` to n-word, r-slur, f-slur,
tranny/trannie, and chink/ching chong/chigga. `SLUR_TIER_RULESET` combines both
tokens; `SLUR_TIERS` maps `"low"` / `"severe"` to the tier
rulesets; `SLUR_TIER_ORDER` is `("low", "severe")`. `slur_ruleset` selects
the tiered ruleset at or above a minimum tier:

```python
slur_ruleset(min_tier: Literal["low", "high"] = "low") -> RuleSet
```

`"low"` returns the combined tier ruleset; `"high"` returns only the severe
tier (`SLUR_TIER_2_RULESET`). `len(ruleset)` and `bool(ruleset)` reflect the number of
token rules; a token with multiple patterns counts once.

## Rule

```python
Rule(name: str, pattern: str, replacement: str | Callable)  # mezzoguard.cleaner import
```

One named alternative in the combined masking alternation. The alternation is
compiled once per rule layout and cached, so building cleaners repeatedly is
cheap.

## Behavior notes

- `clean()`'s pipeline is fixed and order-dependent: safe input cap → optional raw
  slur/bypass mask for invisible-character branches → Unicode decomposition/NFKC
  with combining marks/fillers stripped → strip invisibles, lone surrogates, and
  non-whitespace controls → collapse whitespace → masking over one combined
  alternation repeated to a fixed point → safe output cap. (No post-mask
  collapse: replacements are whitespace-free tokens, so the collapsed form is
  preserved.)
- Output is always UTF-8 encodable (no lone surrogates) and NFKC-normalized.
  Accented text is de-accented as part of combining-mark stripping. Custom
  `RuleSet` tokens are emitted in the same normalized form.
- Cleaning is idempotent: masking repeats to a fixed point so boundary-dependent
  matches (adjacent shortcodes/domains/emails) resolve in one call, and emitted
  tokens are opaque to the rules, including when followed by combining marks.
- Emails always collapse to `[LINK]`, exactly like URLs (including `mailto:`).
  Supported forms include quoted/apostrophe local parts, Unicode domains,
  spaced-dot domains, bracket IPv4/IPv6 literals, `localhost`, and malformed
  multi-`@` chains.
- Explicit links (`scheme://` with a payload such as `http(s)://`, `ws://`,
  `ssh://`, `file://`; `www.` hosts with a letter-starting hostname; colon
  schemes `http:`, `https:`, `ftp:`, `mailto:`, `javascript:`, `data:`,
  `vbscript:`, and obfuscated `hxxp(s):`) are masked. Scheme-only/incomplete
  forms (`http:`, `http://`, `mailto:`, `ws://`, `www.`) are preserved.
  Trailing punctuation, Markdown delimiters, unbalanced closing brackets
  followed by text, and CJK/em dash punctuation are preserved.
- Bare scheme-less domains (`example.com`, `bit.ly/...`, IPv4/localhost),
  protocol-relative `//example.com`, spaced/double-dot domains, and
  `[.]`-obfuscated domains are preserved by the shared rules. `DiscordCleaner`
  (and `AutoCleaner`) masks bare `discord.gg` invites as the only bare-domain
  exception, including optional port/query/fragment suffixes and balanced path
  parentheses; larger hosts (`discord.gg.evil.com`), `discord.com/invite`,
  `dsc.gg`, and `@discord.gg` remain untouched without an explicit scheme.
- Markdown `_`/`__` delimiters do not block link, email, mass-ping, Reddit, or
  Twitter masking, and a URL immediately after a word character is masked.
- Real Unicode emoji (Extended_Pictographic ZWJ sequences, modifiers, keycaps,
  flags) are preserved; malformed tag sequences and non-emoji ZWJ sequences are
  sanitized.
- Discord bare `@name` / `#channel` text is deliberately left alone, apart from
  its `discord.gg` invite rule.
- Unknown shortcodes with at least one letter become `:emoji:`; numeric-only
  forms such as `:100:` are preserved, and C++ scope resolution
  (`std::vector::size`) is left alone.
- With `mask_slurs=True`, seven fixed slur/bypass families are replaced with
  `[slur]` by `clean()`, covering their documented leet, spacing,
  punctuation-separator, and invisible-character variants while leaving
  documented benign look-alikes untouched. Links and emails are matched before
  slurs.
- With `mask_ruleset=True`, the object's `ruleset` token rules are applied by
  `clean()` after the built-in link/email/platform rules. Keys are replacement
  tokens and values may hold multiple patterns per token. Emitted token text is
  normalized and protected from re-matching, keeping repeated cleaning
  idempotent even when a pattern would otherwise match its own token.
  `mask_slurs` and `mask_ruleset` are independent and both default to `False`.
- `violates()` / `violation_names()` / `violation_tokens()` use the object's
  `ruleset` (default `SLUR_RULESET`, independent of masking flags) on the raw
  and normalized text, without masking or truncating it. Both raw
  invisible-character bypasses and normalized evasions are covered.
- Trade-offs kept for compatibility: fixed tokens are indistinguishable from
  literal user-typed token text; role mentions become `@ping`; custom emoji and
  URL/email identity are collapsed; code-block/escaped mentions are still
  masked; there is no source-span map; homoglyph folding is pattern-local
  only (slur/handle/shortcode/URL/scheme patterns accept Cyrillic/Greek/
  small-cap/UTS #39 confusable look-alikes) with no generic transliteration
  beyond NFKC/combining-mark stripping. Discord mass pings are exact-text
  only. Custom `RuleSet` patterns are not confusable-expanded, and preset
  `matches(raw)` does not normalize NFKC forms (the cleaner's `violates()`
  does). Bare scheme-less domains are intentionally preserved because most
  sites/renderers do not reliably auto-link them; only explicit link forms are
  masked, with a single Discord-specific exception for bare `discord.gg`
  invites. Colon-separated identifiers attached to a word (`key:value:extra`)
  and C++ scope resolution (`std::vector::size`) are not shortcodes.

## See also

- [Text Cleaner]({{ '/text-cleaner/' | relative_url }}) — the guide with before/after examples.
- [Scanning]({{ '/scanning/' | relative_url }}) — what to do with the cleaned text.
