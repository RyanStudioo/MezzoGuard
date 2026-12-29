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
   split a mention/handle, Reddit reference, emoji grapheme, shortcode, or angle
   construct.
2. **Unicode normalization** — text is decomposed, non-emoji combining marks,
   variation selectors, and filler characters are stripped, and the result is
   NFKC-normalized (fullwidth and compatibility forms fold to their plain
   equivalents).
3. **Character sanitization** — invisible format characters are stripped,
   except emoji ZWJ sequences and tag sequences (so 👨‍👩‍👧‍👦 survives intact).
   Lone surrogates, unassigned code points, and non-whitespace control
   characters (NUL, ESC, DEL, C1) are also removed, while whitespace controls (tabs, newlines) are kept for
   the next stage.
4. **Whitespace collapse** — every whitespace run becomes a single space.
5. **Masking** over one combined alternation, repeated to a fixed point (a
   bounded number of passes). Re-masking resolves boundary changes in the same
   `clean()` call — for example a shortcode or email immediately beside an
   explicit URL is masked after the neighbor becomes a token, not only on a later
   call. When `mask_slurs=True`, raw slur/bypass matches that rely on invisible
   characters are masked before sanitization, and the normalized result is
   checked again.
6. **Output cap** — if replacements expanded the text past 4,000 code points,
   the output is truncated at a safe token/grapheme boundary.

The fixed-point masking design is what makes cleaners **idempotent**: emitted
tokens are never re-scanned by later rules, and any boundary-dependent matches
are resolved before `clean()` returns, so cleaning an already-clean output is a
no-op. Combining marks and fillers cannot compose with an emitted token —
they are stripped before masking, and custom `RuleSet` tokens are emitted in
the same normalized form.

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
| `<@123>`, `<@!123>`, `<@&456>` (role) | `@ping` | User/role mentions (also accepts CJK/math angle brackets `〈@123〉`, `⟨@123⟩`) |
| `<#456>` | `#chat` | Channel references |
| `@everyone`, `@here` | `@mass` | Mass pings — **exact text match only** |
| `<:name:789>`, `<a:name:789>` | `:emoji:` | Custom server emoji |
| `<t:1740000000:R>`, `</command:name>`, `<id:foo>` | unchanged | Known protected markup — consumed so inner rules leave it alone (a slash construct containing `://` or `@` is *not* protected, so `</x:https://evil.com>` still masks the URL) |
| `<@123 >`, `<@123abc>`, `<:smile:123` | `@ping` / `:emoji:` | Malformed/truncated angle constructs are consumed whole instead of leaking fragments |

Discord additionally masks bare `discord.gg` invite links even without a
scheme or `www.` prefix. Other scheme-less hosts are left untouched everywhere,
including Discord. Ordinary sentence prose is never treated as a link.

Mass pings are matched as the exact literal text `@everyone` or `@here`
(case-insensitive after Unicode normalization). Look-alike spellings such as
`@еveryone` (Cyrillic е), `@ᴇᴠᴇʀʏᴏɴᴇ`, or separator-split forms such as
`@every-one` are deliberately **not** treated as mass pings: Discord itself
only triggers the ping for the exact token, so a look-alike does not ping
anyone. On cleaners that also enable Twitter handles (for example
`AutoCleaner`), a bare `@еveryone` is still masked as a mention (`@ping`).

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
| `u/alice`, `/u/alice` | `@ping` | User references (slash also matches `∕`/`⁄`) |
| `r/python`, `/r/python` | `#chat` | Subreddit references (slash also matches `∕`/`⁄`) |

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
| `@alice` (any length; `@a@b` chains count as one) | `@ping` | Handles |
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
spacing in every family (`f a g g o t`, `r e t a r d`), any non-word separator
including punctuation, censor symbols, emoji, private-use characters and
invisible/variation selectors (`n&igger`, `n*gger`, `n--igger`, `n👍igger`),
look-alike glyph substitutions from other scripts (`nіgger` with a Cyrillic і,
`βitch` with Greek beta, `fΛggot`, `ɴɪɢɢᴇʀ` in small caps, regional-indicator
and negative-circled letters, and single-character Unicode confusables for
common scripts), digraph substitutions (`rnidget`/`miclget` for `midget`,
`clhink` for `chink`), upside-down reversed spellings (`ɹǝ66ıu`), camelCase or
digit-fused forms (`helloNiggerWorld`, `nigger123`), and Markdown underscore
wrapping (`_nigger_`). Common near-misses such as `Niger`, `neighbor`,
`nigh`, `nib`, `neg`, `FAQ`, `Feb`, and `fab` are explicitly left alone
rather than being flagged as slurs:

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
  Token output is normalized with the cleaner's output rules (NFKC and
  combining-mark stripping) and protected from re-matching, so cleaning stays
  idempotent even if a pattern matches its own token or a token contains
  non-ASCII characters.
- `SLUR_RULESET` can be imported directly when customizing or composing rules:
  `from mezzoguard import SLUR_RULESET`.
- Always check the raw row, not cleaned output: `violates(cleaner.clean(raw))`
  can miss violations because `clean()` may already have masked or truncated
  them.

## Links and emails

Link masking is shared by every cleaner. Only explicit link forms are masked
(schemes, `www.`, and email addresses); bare scheme-less domains are generally
preserved because browsers and sites differ widely on whether they auto-link
them:

| Input | Output |
|-------|--------|
| `see [docs](https://example.com/x) now` | `see [docs]([LINK]) now` |
| `![alt text](https://example.com/a.png)` | `![alt text]([LINK])` |
| `<https://example.com>` | `[LINK]` |
| `go to https://example.com.` | `go to [LINK].` — trailing punctuation is preserved |
| `mail foo@example.com now` | `mail [LINK] now` |
| `www.example.com/path` | `[LINK]` |
| `example.com/path` | `example.com/path` — no scheme/`www.` |
| `discord.gg/abc123` | `discord.gg/abc123` in base/Reddit/Twitter; `[LINK]` in Discord/Auto |
| `https://discord.gg/abc123` | `[LINK]` — explicit scheme is masked everywhere |
| `**https://example.com**` | `**[LINK]**` — Markdown delimiters are preserved |
| `mailto:foo@example.com` | `[LINK]` |

The base cleaner masks any `scheme://` form with a payload (`http://`,
`https://`, `ws://`, `ssh://`, `file://`, …), `www.` hosts with a
letter-starting hostname after the dot, the colon
forms `http:`, `https:`, `ftp:`, `mailto:`, plus
`javascript:`/`data:`/`vbscript:` and obfuscated `hxxp(s):` forms when they
have a payload (other colon schemes such as `tel:` are preserved). Scheme-only
or incomplete strings such as `http:`, `http://`, `mailto:`, `ws://`, and
`www.` are left unchanged rather than leaving a dangling punctuation artifact;
`www.1`/`www.123` are not treated as `www.` hosts. Look-alike
letters in colon schemes are accepted too (`һttp:example.com`). Bare
scheme-less hosts (`example.com`, `bit.ly/…`, `youtu.be/…`, IPv4/IPv6 literals,
`localhost`), protocol-relative `//example.com`, spaced/double-dot domains,
and obfuscated dots (`example[.]com`, `example .com`, `example..com`) are not
masked by the shared rules. `DiscordCleaner` (and therefore `AutoCleaner`) adds
a single bare-domain exception for `discord.gg` invites, including paths such
as `discord.gg/abc123`, balanced path parentheses, and optional port/query/
fragment suffixes; larger hosts such as `discord.gg.evil.com` and handles like
`@discord.gg` are not partially masked. `discord.com/invite/...`, `dsc.gg`, and
similar hosts stay untouched unless they include an explicit link form.

Email addresses — including quoted local parts, apostrophe local parts
(`o'brien@example.com`), Unicode domains, spaced-dot forms
(`foo@example .com`), IPv4/IPv6 literals (`foo@[IPv6:2001:db8::1]`),
`localhost`, `mailto:` links, and multi-`@` malformed forms — collapse to the
same `[LINK]` token as URLs. Unknown shortcodes are masked, but
colon-separated identifiers attached to a word (`key:value:extra`, `urn:isbn:…`)
and C++ scope resolution (`std::vector::size`, `::std::vector`) are not treated
as shortcodes. Mentions inside Markdown link text are still masked — the link
*destination* is replaced while the text is cleaned with the non-Markdown
rules. Markdown `_`/`__` delimiters do not block masking, and trailing
punctuation, Markdown delimiters (`*`, `_`, `~`, `` ` ``, `|`), unbalanced
closing brackets before following text, and CJK/em dash punctuation are
preserved rather than swallowed into the link.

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
- Cleaning is idempotent — masking runs to a fixed point so boundary changes
  are resolved in one call, and tokens are opaque to the rules.
- Cleaning takes no per-rule configuration: emails always become `[LINK]`,
  shortcodes always use the bundled table, and Discord bare `@name` text is
  always left alone. Detection accepts an optional `ruleset` on the cleaner.
- Known trade-offs: fixed token text is indistinguishable from literal copies
  typed by a user (for example a literal `[LINK]` or `@ping` is unchanged);
  role mentions collapse to `@ping`; custom emoji names and URL/email identities
  are intentionally collapsed to `:emoji:`/`[LINK]`; mentions inside code
  blocks or escaped text are still masked; and `clean()` returns only the
  string, with no source-span/offset map. Look-alike glyphs are accepted only
  where they matter: the slur patterns, handles, shortcodes, protected
  markup, and URLs match Cyrillic/Greek/small-cap/Unicode-confusable glyphs
  (`nіgger`, `@аlice`, `:blobcаt:`, `һttp:example.com`), while Discord mass
  pings are intentionally exact-text only (`@everyone`/`@here`), so
  `@еveryone` is not a mass ping. General text is never transliterated beyond
  NFKC/combining-mark stripping, so legitimate Cyrillic/Greek prose passes
  through unchanged. Remaining limitations: custom `RuleSet` patterns are used
  verbatim without confusable-glyph expansion (the built-in `violates()` check
  still normalizes NFKC forms, but raw `.matches()` on a preset only sees the
  raw characters). Scheme-less bare domains are intentionally not masked by
  the shared rules because most sites/renderers do not reliably auto-link them;
  only explicit link forms are masked, with a single Discord-specific exception
  for bare `discord.gg` invites.

## See also

- [Scanning]({{ '/scanning/' | relative_url }}) and [Redaction]({{ '/redaction/' | relative_url }}) — what to do after cleaning.
- [Cleaner API]({{ '/api/cleaner/' | relative_url }}) — exact signatures.
