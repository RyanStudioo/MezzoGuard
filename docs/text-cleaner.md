---
layout: page
title: Text Cleaner
---

Before text reaches a model, `mezzoguard.cleaner` normalizes it and masks
platform-specific references (and, optionally, slurs). Two reasons this matters:

1. **Normalization defeats tricks.** Homoglyphs (`＠everyone`), invisible
   characters, and zero-width joiners smuggled into text are folded away, so a
   guard sees the message as it reads.
2. **Masking protects people and focuses the model.** Usernames, pings, and
   links become short synthetic tokens, so the model scores *content* rather
   than getting distracted by (or learning) handles.

The cleaner is independent of guards — it is plain regex/Unicode processing
with no model involved.

## The pipeline

Every cleaner runs the same fixed pipeline; only the platform rule block
differs:

1. **Cap** the input at 4,000 code points, backing the cut off if it would
   split a mention, emoji grapheme, shortcode, or angle construct.
2. **Unicode normalization** — text is decomposed, non-emoji combining marks,
   variation selectors, and filler characters are stripped, and the result is
   NFKC-normalized (fullwidth and compatibility forms fold to their plain
   equivalents).
3. **Character sanitization** — invisible format characters are stripped,
   except emoji ZWJ sequences and tag sequences (so 👨‍👩‍👧‍👦 survives intact).
   Lone surrogates and non-whitespace control characters (NUL, ESC, DEL, C1)
   are also removed, while whitespace controls (tabs, newlines) are kept for
   the next stage.
4. **Whitespace collapse** — every whitespace run becomes a single space.
5. **One masking pass** over a single combined alternation. No final
   collapse is needed: every replacement is a whitespace-free token, so the
   collapsed whitespace from step 4 survives masking unchanged. When
   `mask_slurs=True`, raw slur/bypass matches that rely on invisible characters
   are masked before sanitization, and the normalized result is checked again.
6. **Output cap** — if replacements expanded the text past 4,000 code points,
   the output is truncated at a safe token/grapheme boundary.

The single-pass design is what makes cleaners **idempotent**: emitted tokens
are never re-scanned by later rules, so cleaning an already-clean output is a
no-op. Combining marks and fillers cannot compose with an emitted token —
they are stripped before masking.

## Output tokens

Five synthetic tokens are emitted by default; `mask_slurs=True` adds `[slur]`:

| Token | Replaces | Example |
|-------|----------|---------|
| `[LINK]` | URLs, autolinks, Markdown link destinations, email addresses | `https://example.com` |
| `[slur]` | With `mask_slurs=True`: seven slur/bypass families, including leet, spacing, and invisible-character variants | `n1gga`, `ni g g a` |
| `[slur:low]` | With `ruleset=SLUR_TIER_RULESET` / `SLUR_TIER_1_RULESET` and `mask_ruleset=True`: tier 1 low-severity terms | `bitch`, `dyke` |
| `[slur:severe]` | With `ruleset=SLUR_TIER_RULESET` / `SLUR_TIER_2_RULESET` and `mask_ruleset=True`: tier 2 severe slurs | `n1gga`, `faggot`, `ching chong` |
| `@ping` | User mentions (all platforms) | `<@123>`, `u/alice`, `@bob` |
| `@mass` | Mass pings | `@everyone`, `@here` |
| `#chat` | Channels and subreddits | `<#456>`, `r/python` |
| `:emoji:` | Custom server emoji and unknown shortcodes | `<:name:123>` |

Real Unicode emoji — including ZWJ sequences, skin-tone modifiers, keycaps,
and flags — are preserved as-is. Known shortcodes (`:smile:`) are preserved
using the bundled gemoji table; unknown alphabetic shortcodes
(`:notarealemoji:`) become `:emoji:`. Numeric-only forms such as `:100:` are
left alone so clock times and ratios are not mangled.

## Choosing a cleaner

```python
from mezzoguard import AutoCleaner, DiscordCleaner, RedditCleaner, TextCleaner, TwitterCleaner
```

| Cleaner | Platform rules it adds |
|---------|------------------------|
| `TextCleaner` | None — links, emails, optional slurs (`mask_slurs=True` or tiered `ruleset=...`), and shortcodes only. |
| `DiscordCleaner` | Mass pings, role/user/channel mentions, custom emoji. |
| `RedditCleaner` | `u/` and `r/` references (with or without a leading slash). |
| `TwitterCleaner` | `@handle` references. |
| `AutoCleaner` | All of the above, in specificity order. |

### Discord

```python
from mezzoguard import DiscordCleaner

DiscordCleaner().clean("<@123> <#456> @everyone <:blob:789>")
# '@ping #chat @mass :emoji:'
```

| Input | Output | Rule |
|-------|--------|------|
| `<@123>`, `<@!123>`, `<@&456>` (role) | `@ping` | User/role mentions |
| `<#456>` | `#chat` | Channel references |
| `@everyone`, `@here` | `@mass` | Mass pings |
| `<:name:789>`, `<a:name:789>` | `:emoji:` | Custom server emoji |
| `<t:1740000000:R>`, `</command:name>`, `<id:foo>` | unchanged | Known protected markup — consumed so inner rules leave it alone |

Unknown `<word:...>` constructs are not protected wholesale, so URLs or mass
pings inside them are still masked. Role mentions (`<@&123>`) currently
collapse to `@ping` like user mentions. Bare `@name` and `#channel` text is
deliberately **left alone**: it is indistinguishable from prose, and Discord's
real markup is always angle-bracketed.

### Reddit

```python
from mezzoguard import RedditCleaner

RedditCleaner().clean("see /u/alice and r/python")
# 'see @ping and #chat'
```

| Input | Output | Rule |
|-------|--------|------|
| `u/alice`, `/u/alice` | `@ping` | User references |
| `r/python`, `/r/python` | `#chat` | Subreddit references |

`@name` is not a native Reddit mention, so it is untouched; ordinary Markdown
syntax is preserved.

### Twitter / X

```python
from mezzoguard import TwitterCleaner

TwitterCleaner().clean("hi @alice https://x.com/@bob")
# 'hi @ping [LINK]'
```

| Input | Output | Rule |
|-------|--------|------|
| `@alice` (handles up to 15 chars) | `@ping` | Handles |
| `#hashtag`, `$ticker` | unchanged | Deliberately preserved |

Note how `https://x.com/@bob` becomes `[LINK]` and never a handle — links and
emails are always matched *before* platform mentions.

### Auto

`AutoCleaner` applies every platform rule block in one pass, ordered by
specificity: Discord angle markup and mass pings first, then Reddit references,
then Twitter handles. It does not need platform detection:

```python
from mezzoguard import AutoCleaner

AutoCleaner().clean("<@123> u/alice r/python @bob @everyone")
# '@ping @ping #chat @ping @mass'
```

The ordering is why `<@123>` is a Discord mention and `@everyone` a mass ping
rather than a Twitter handle — the most specific rule wins. Because `AutoCleaner`
also enables the Twitter rule block, bare Discord-style `@name` text becomes
`@ping` there even though `DiscordCleaner` leaves it alone.

## Slurs and bypasses

Slur masking is off by default and is shared by every cleaner when enabled with
`mask_slurs=True`:

```python
from mezzoguard import TextCleaner

TextCleaner().clean("hello n1gga")                 # 'hello n1gga'
TextCleaner(mask_slurs=True).clean("hello n1gga")  # 'hello [slur]'
```

It covers seven fixed families: n-word, r-slur, f-slur, schizo, tranny, midget,
and chink. The patterns catch common leetspeak, repeated letters, letter
spacing, punctuation separators, and invisible/variation-selector bypasses:

| Input | Output |
|-------|--------|
| `hello n1gga` | `hello [slur]` |
| `ni g g a` | `[slur]` |
| `ni\ufe0f\ufe0fa` | `[slur]` |
| `f4ggot!` | `[slur]!` |
| `snigger`, `niggardly`, `mustard`, `Tardis`, `night`, `retardation` | unchanged — benign look-alikes |

Slurs inside URLs or email addresses are consumed by the earlier link/email
rule (`[LINK]`), while slurs in Markdown link text become `[slur]` and the
destination becomes `[LINK]`.

### Severity tiers

The flat `SLUR_RULESET` preset is kept for backward compatibility. For
severity-tiered output, use the importable tier presets with `mask_ruleset=True`:

```python
from mezzoguard import SLUR_TIER_RULESET, TextCleaner

tiered = TextCleaner(ruleset=SLUR_TIER_RULESET, mask_ruleset=True)
tiered.clean("bitch and n1gga")          # "[slur:low] and [slur:severe]"
tiered.violation_names("bitch and n1gga")  # {"[slur:low]", "[slur:severe]"}
```

| Tier | Token | Preset | Included terms |
|------|-------|--------|----------------|
| 1 — low | `[slur:low]` | `SLUR_TIER_1_RULESET` | `bitch`, `dyke`, `schizo`, `midget` |
| 2 — severe | `[slur:severe]` | `SLUR_TIER_2_RULESET` | fag/faggot, tranny/trannie, n-word, r-word, chink/ching chong/chigga |

`SLUR_TIER_RULESET` combines both tiers, `SLUR_TIERS` maps `"low"` and
`"severe"` to their individual rulesets, and `SLUR_TIER_ORDER` is the ordered
tier tuple. Use `slur_ruleset("low" | "high")` to build a ruleset at or above
a minimum tier and pass it to the cleaner (`"high"` means the severe tier):

```python
from mezzoguard import TextCleaner, slur_ruleset

low_floor = TextCleaner(ruleset=slur_ruleset("low"))
high_floor = TextCleaner(ruleset=slur_ruleset("high"))
low_floor.violates("bitch")  # True
high_floor.violates("bitch")  # False
high_floor.violates("n1gga")  # True
high_floor.violation_names("bitch n1gga")  # {"[slur:severe]"}
```

The tier presets include only these requested terms. Patterns catch common
leetspeak, spacing, punctuation-separator, and invisible-character variants
while leaving benign look-alikes such as `dike`, `snigger`, `niggardly`,
`mustard`, `Tardis`, `phage`, `retardation`, and `night` untouched.

## Rulesets and boolean checks

Every cleaner holds a `ruleset` on the object and exposes `violates(text)` for a
boolean check. The default ruleset is `SLUR_RULESET`; pass a custom `RuleSet` or
mapping to check other rules:

```python
from mezzoguard import RuleSet, SLUR_RULESET, TextCleaner

cleaner = TextCleaner()
cleaner.ruleset is SLUR_RULESET  # True
cleaner.violates("hello n1gga")  # True
cleaner.violation_names("hello n1gga")  # {"[slur]"}

# Token keys: clean() replaces matches with the key when mask_ruleset=True
rules = RuleSet({"[PROMO]": [r"\bbuy now\b", r"\bdiscount\b"]})
custom = TextCleaner(ruleset=rules, mask_ruleset=True)
custom.violates("BUY NOW today")  # True
custom.clean("BUY NOW today")  # "[PROMO] today"
```

- RuleSet keys are replacement tokens; values are one pattern or a sequence of
  patterns that all map to that token. `SLUR_RULESET` is the importable preset
  mapping `[slur]` to the seven fixed families.
- `violates(text)` returns `True` if any rule in `self.ruleset` matches the raw
  text or its cleaner-normalized form (so invisible-character bypasses like
  `ni\ufe0f\ufe0fa` are still caught). It returns a `bool` and short-circuits.
- `violation_names(text)` / `violation_tokens(text)` return all matching keys
  (replacement tokens).
- Detection never masks, truncates, or calls `clean()`, and it checks the full
  row — even past the 4,000-character cleaning cap.
- `mask_slurs=True` applies the built-in `SLUR_RULESET` during `clean()`;
  `mask_ruleset=True` applies the object's `ruleset` during `clean()` after the
  built-in link/email/platform rules. Both are off by default and independent,
  so a custom `ruleset` does not change `clean()` unless `mask_ruleset=True`.
  Token output is protected from re-matching, so cleaning stays idempotent even
  if a pattern matches its own token.
- `SLUR_RULESET` can be imported directly when customizing or composing rules:
  `from mezzoguard import SLUR_RULESET`.
- Always check the raw row, not cleaned output: `violates(cleaner.clean(raw))`
  can miss violations because `clean()` may already have masked or truncated
  them.

## Links and emails

Link masking is shared by every cleaner:

| Input | Output |
|-------|--------|
| `see [docs](https://example.com/x) now` | `see [docs]([LINK]) now` |
| `![alt text](https://example.com/a.png)` | `![alt text]([LINK])` |
| `<https://example.com>` | `[LINK]` |
| `go to https://example.com.` | `go to [LINK].` — trailing punctuation is preserved |
| `mail foo@example.com now` | `mail [LINK] now` |
| `www.example.com/path` | `[LINK]` |
| `discord.gg/abc123` | `[LINK]` — scheme-less domains/invites are masked |
| `hxxps://example[.]com` | `[LINK]` — obfuscated schemes/dots are masked |
| `**https://example.com**` | `**[LINK]**` — Markdown delimiters are preserved |
| `mailto:foo@example.com` | `[LINK]` |

Scheme-less domains and common invites (`discord.gg`, `discord.com/invite`,
`youtu.be`, `bit.ly`, `t.co`, IPv4 literals, …) are masked, as are `http:`,
`https:`, `ftp:`, `hxxp(s):`, `mailto:`, and `//` forms. Email addresses —
including quoted local parts, Unicode domains, IP literals, `localhost`,
`mailto:` links, and multi-`@` malformed forms — collapse to the same `[LINK]`
token as URLs. Mentions inside Markdown link text are still masked — the link
*destination* is replaced while the text is cleaned with the non-Markdown
rules. Markdown `_`/`__` delimiters do not block masking, and trailing
punctuation, Markdown delimiters (`*`, `_`, `~`, `` ` ``, `|`), and CJK/em dash
punctuation are preserved rather than swallowed into the link.

## Convenience functions

```python
from mezzoguard import clean_auto, clean_discord, clean_reddit, clean_text, clean_twitter

clean_text(raw, platform="discord")  # "generic", "auto"/"all", "discord", "reddit", "twitter"/"x"
clean_auto(raw)
clean_discord(raw)
clean_reddit(raw)
clean_twitter(raw)
```

`clean_text(text, platform)` accepts the same names as `get_cleaner`, which
builds a cleaner instance from a name:

```python
from mezzoguard.cleaner import get_cleaner

cleaner = get_cleaner("reddit")   # RedditCleaner()
cleaner = get_cleaner("x")        # TwitterCleaner()
get_cleaner("nope")               # ValueError listing supported platforms
```

Cleaners are cheap to build (rule layouts are compiled once and cached), so
the convenience functions building a fresh cleaner per call are fine. For hot
paths, keep one instance:

```python
cleaner = AutoCleaner()
for message in messages:
    process(cleaner.clean(message))
```

## Combining with a guard

Clean, then scan or redact:

```python
from mezzoguard import AutoCleaner, Guard

cleaner = AutoCleaner()
guard = Guard("RyanStudio/Mezzo-Content-Guard-Small")

result = guard.scan(cleaner.clean(raw_message))
redacted = guard.redact(cleaner.clean(raw_message))
```

## Good to know

- Input is capped at 4,000 code points **before** masking (the `MAX_TEXT_LENGTH`
  constant), and output is capped at 4,000 code points **after** masking, with
  cuts backed off so tokens, emoji, and Markdown delimiters are not split. A
  trailing token that would cross the cap is dropped rather than left as a raw
  fragment.
- Output is always encodable as UTF-8: lone surrogates and non-whitespace
  control characters are removed, combining marks/fillers are stripped, and the
  result is NFKC-normalized. This includes non-Latin scripts (combining marks
  are stripped globally, so accented text is de-accented).
- Non-string input raises `TypeError`.
- Cleaning is idempotent — tokens are opaque to the rules.
- Cleaning takes no per-rule configuration: emails always become `[LINK]`,
  shortcodes always use the bundled table, and Discord bare `@name` text is
  always left alone. Detection accepts an optional `ruleset` on the cleaner.
- Known trade-offs: fixed token text is indistinguishable from literal copies
  typed by a user (for example a literal `[LINK]` or `@ping` is unchanged);
  role mentions collapse to `@ping`; custom emoji names and URL/email identities
  are intentionally collapsed to `:emoji:`/`[LINK]`; mentions inside code
  blocks or escaped text are still masked; and `clean()` returns only the
  string, with no source-span/offset map. There is no generic homoglyph
  folding beyond NFKC/combining-mark stripping; when enabled, the fixed and
  tiered slur rules cover their documented leetspeak and invisible-character
  bypasses.

## See also

- [Scanning]({{ '/scanning/' | relative_url }}) and [Redaction]({{ '/redaction/' | relative_url }}) — what to do after cleaning.
- [Cleaner API]({{ '/api/cleaner/' | relative_url }}) — exact signatures.
