import re
import unicodedata

import pytest

from mezzoguard.cleaner import (
    CHANNEL_TOKEN,
    EMOJI_TOKEN,
    LINK_TOKEN,
    MASS_PING_TOKEN,
    MAX_TEXT_LENGTH,
    SLUR_LOW_TOKEN,
    SLUR_RULESET,
    SLUR_SEVERE_TOKEN,
    SLUR_TIER_1_RULESET,
    SLUR_TIER_2_RULESET,
    SLUR_TIER_ORDER,
    SLUR_TIER_RULESET,
    SLUR_TIERS,
    SLUR_TOKEN,
    USER_MENTION_TOKEN,
    AutoCleaner,
    DiscordCleaner,
    RedditCleaner,
    RuleSet,
    TextCleaner,
    TwitterCleaner,
    clean_auto,
    clean_discord,
    clean_reddit,
    clean_text,
    clean_twitter,
    get_cleaner,
    slur_ruleset,
)


@pytest.fixture(scope="module")
def discord():
    return DiscordCleaner()


@pytest.fixture(scope="module")
def reddit():
    return RedditCleaner()


@pytest.fixture(scope="module")
def twitter():
    return TwitterCleaner()


@pytest.fixture(scope="module")
def auto():
    return AutoCleaner()


@pytest.fixture(scope="module")
def generic():
    return TextCleaner()


# ---------------------------------------------------------------------------
# Pipeline: normalization, invisibles, whitespace
# ---------------------------------------------------------------------------


def test_nfkc_normalization_folds_fullwidth_characters(discord):
    assert discord.clean("＠everyone") == MASS_PING_TOKEN
    assert discord.clean("＠ＨＥＲＥ") == MASS_PING_TOKEN
    assert TextCleaner().clean("Ｈ＃") == "H#"


def test_zero_width_characters_are_removed_from_words(generic):
    assert generic.clean("ig\u200bnore\u200cme\ufeff") == "ignoreme"


def test_zwj_survives_only_between_pictographs(generic):
    family = "👨\u200d👩\u200d👧\u200d👦"
    assert generic.clean(family) == family
    assert generic.clean("a\u200db") == "ab"


def test_whitespace_runs_collapse(generic):
    assert generic.clean("  a\u00a0\u00a0\tb\n\n c  ") == "a b c"


def test_non_whitespace_control_characters_are_removed(generic):
    assert generic.clean("ig\x00nore\x07 \x1b[31mred\x7f and \x9fmore") == "ignore [31mred and more"
    # Whitespace control characters still separate words instead of vanishing.
    assert generic.clean("a\tb\nc\vd\fe\rf\x85g\x1ch") == "a b c d e f g h"


def test_lone_surrogates_are_removed(generic):
    assert generic.clean("ig\ud800nore\udfffd") == "ignored"
    assert generic.clean("ht\ud800tp://example.com") == "[LINK]"
    assert generic.clean("👍\ud800👍") == "👍👍"


def test_output_is_always_utf8_encodable_and_nfkc_normalized(generic):
    text = "  \x00\ud800\t@here \x1b[0m 👍🏽 foo@example.com \x9f  "
    output = generic.clean(text)
    assert output.encode("utf-8").decode("utf-8") == output
    assert unicodedata.is_normalized("NFKC", output)


# ---------------------------------------------------------------------------
# Links, autolinks, emails, Markdown
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("see [docs](https://example.com/x) now", "see [docs]([LINK]) now"),
        ("![alt text](https://example.com/a.png)", "![alt text]([LINK])"),
        ('[docs](https://example.com "Title")', "[docs]([LINK])"),
        ("<https://example.com>", "[LINK]"),
        ("go to https://example.com.", "go to [LINK]."),
        ("(https://example.com)", "([LINK])"),
        ("https://en.wikipedia.org/wiki/Foo_(bar).", "[LINK]."),
        ("https://example.com/a_(b)).", "[LINK])."),
        ("ftp://example.com/file.txt", "[LINK]"),
        ("www.example.com/path", "[LINK]"),
        ("HTTP://EXAMPLE.COM", "[LINK]"),
        ("mail foo@example.com now", "mail [LINK] now"),
        ("https://user@example.com/path", "[LINK]"),
    ],
)
def test_link_and_email_masking(text, expected):
    assert TextCleaner().clean(text) == expected


@pytest.mark.parametrize("punctuation", [".", ",", ";", ":", "!", "?", '"', "'", "...", "»"])
def test_trailing_url_punctuation_is_preserved(punctuation):
    assert TextCleaner().clean(f"x https://example.com{punctuation}") == f"x [LINK]{punctuation}"


def test_email_masking_is_standardized():
    assert TextCleaner().clean("foo@example.com") == "[LINK]"
    assert DiscordCleaner().clean("foo@example.com") == "[LINK]"
    assert RedditCleaner().clean("foo@example.com") == "[LINK]"
    assert TwitterCleaner().clean("foo@example.com") == "[LINK]"


@pytest.mark.parametrize(
    "text",
    [
        "[docs][ref]",
        "![alt][ref]",
        "tel:+15551234",
        "**bold** _italic_ # heading > quote",
    ],
)
def test_excluded_markdown_and_schemes_are_preserved(text):
    assert TextCleaner().clean(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "mailto:foo@example.com",
        "MAILTO:foo@example.com",
        "<mailto:foo@example.com>",
    ],
)
def test_mailto_emails_are_masked(text):
    assert TextCleaner().clean(text) == LINK_TOKEN


@pytest.mark.parametrize(
    "text",
    [
        "http:example.com",
        "https:example.com",
        "ftp:example.com",
        "hxxps://example.com",
        "hxxp://example.com",
    ],
)
def test_explicit_colon_schemes_are_masked(text):
    assert TextCleaner().clean(text) == LINK_TOKEN


@pytest.mark.parametrize(
    "text",
    [
        "discord.gg/abc123",
        "discord.com/invite/abc123",
        "discordapp.com/invite/abc123",
        "dis.gd/abc",
        "dsc.gg/abc",
        "discord.me/abc",
        "//discord.gg/abc",
        "youtu.be/dQw4w9WgXcQ",
        "bit.ly/3abcde",
        "t.co/abc123",
        "example.com/path",
        "192.168.1.1/admin",
        "example[.]com",
        "example(.)com",
        "//example.com/path",
    ],
)
def test_scheme_less_and_obfuscated_links_are_preserved(text):
    assert TextCleaner().clean(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "foo..bar@example.com",
        "foo@example.com@evil.com",
        "josé@exämple.com",
        "foo@exämple.com",
        '"foo bar"@example.com',
        "foo@[127.0.0.1]",
        "foo@127.0.0.1",
        "foo@localhost",
        "foo@example.c",
        "foo@example.comx",
    ],
)
def test_extended_email_forms_are_masked(text):
    assert TextCleaner().clean(text) == LINK_TOKEN


@pytest.mark.parametrize(("text", "expected"), [("foo@example.com-", "[LINK]-"), ("foo@example.com_", "[LINK]_")])
def test_email_trailing_delimiters_are_preserved(text, expected):
    assert TextCleaner().clean(text) == expected


# ---------------------------------------------------------------------------
# Slur / bypass checks
# ---------------------------------------------------------------------------


def test_slur_masking_is_disabled_by_default():
    assert TextCleaner().clean("nigger") == "nigger"
    assert TextCleaner(False).clean("faggot") == "faggot"
    assert DiscordCleaner().clean("hello nigger") == "hello nigger"


@pytest.mark.parametrize(
    "text",
    [
        "n1gga",
        "N!gger",
        "nibba",
        "nygga",
        "nigha",
        "nlgga",
        "n199a",
        "niggah",
        "niggers",
        "niggaz",
        "ngga",
        "ni g g a",
        "ni\ufe0f\ufe0fa",
        "f4ggot",
        "fggt",
        "phaggot",
        "r3tarded",
        "rtard",
        "libtard",
        "retar ded",
        "retardism",
        "retardedness",
        "schitz",
        "skitzo",
        "tr4nny",
        "trany",
        "trannies",
        "trannys",
        "trannny",
        "m1dget",
        "midgit",
        "ch1nk",
        "chinky",
        "chinaman",
    ],
)
def test_slur_bypasses_are_masked(text):
    assert TextCleaner(mask_slurs=True).clean(text) == SLUR_TOKEN


@pytest.mark.parametrize(
    "text",
    [
        "snigger",
        "niggardly",
        "ritarduendo",
        "Nigjtwing",
        "mustard",
        "tardy",
        "shits",
        "skits",
        "phage",
        "phagocyte",
        "Yiddish",
        "raccoon",
        "fajitas",
        "Tardis",
        "night",
        "nights",
        "nigesh",
        "retardation",
        "\u2764\ufe0f nice night",
    ],
)
def test_benign_words_are_not_masked_as_slurs(text):
    assert TextCleaner(mask_slurs=True).clean(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello nigger world", f"hello {SLUR_TOKEN} world"),
        ("NIGGER!", f"{SLUR_TOKEN}!"),
        ("n\u0301igger", SLUR_TOKEN),
        ("n\u3164igger", SLUR_TOKEN),
        ("n\u200bigger", SLUR_TOKEN),
        ("nigger@example.com", LINK_TOKEN),
        ("https://example.com/faggot", LINK_TOKEN),
        ("[nigger](https://example.com)", f"[{SLUR_TOKEN}]({LINK_TOKEN})"),
    ],
)
def test_slurs_are_masked_in_context_and_after_evasion_normalization(text, expected):
    assert TextCleaner(mask_slurs=True).clean(text) == expected


@pytest.mark.parametrize(
    "cleaner",
    [
        TextCleaner(mask_slurs=True),
        AutoCleaner(mask_slurs=True),
        DiscordCleaner(mask_slurs=True),
        RedditCleaner(mask_slurs=True),
        TwitterCleaner(mask_slurs=True),
    ],
)
def test_slur_masking_is_shared_by_all_cleaners_and_idempotent(cleaner):
    output = cleaner.clean("hello nigger and faggot")
    assert output == f"hello {SLUR_TOKEN} and {SLUR_TOKEN}"
    assert cleaner.clean(output) == output


# ---------------------------------------------------------------------------
# Rulesets and violation checks
# ---------------------------------------------------------------------------


def test_ruleset_lives_on_cleaner_and_checks_slurs_by_default():
    cleaner = TextCleaner()
    assert cleaner.ruleset is SLUR_RULESET
    assert cleaner.violates("hello n1gga") is True
    assert cleaner.violates("hello world") is False
    assert cleaner.violation_names("hello n1gga") == {SLUR_TOKEN}
    assert cleaner.violation_tokens("hello n1gga") == {SLUR_TOKEN}
    assert cleaner.violation_names("hello world") == set()


def test_custom_ruleset_mapping_is_stored_and_used_for_checks():
    ruleset = RuleSet({"promo": r"\b(?:buy now|discount)\b", "url": r"https?://\S+"})
    cleaner = TextCleaner(ruleset=ruleset)
    assert cleaner.ruleset is ruleset
    assert cleaner.violates("BUY NOW") is True
    assert cleaner.violation_names("buy now https://example.com") == {"promo", "url"}
    assert cleaner.violates("nothing to see") is False

    from_mapping = TextCleaner(ruleset={"spam": r"\bspam\b"})
    assert from_mapping.violates("this is SPAM") is True
    assert from_mapping.violation_names("this is SPAM") == {"spam"}


def test_ruleset_does_not_change_clean_behavior():
    cleaner = TextCleaner(ruleset={"promo": r"\bbuy now\b"})
    assert cleaner.clean("buy now") == "buy now"

    slur_cleaner = TextCleaner(mask_slurs=True, ruleset={"other": r"x"})
    assert slur_cleaner.clean("nigger") == SLUR_TOKEN
    assert slur_cleaner.violates("nigger") is False


def test_custom_token_ruleset_masks_and_checks_when_enabled():
    ruleset = RuleSet({"[PROMO]": r"\b(?:buy now|discount)\b", "[URL]": r"https?://\S+"})
    cleaner = TextCleaner(ruleset=ruleset, mask_ruleset=True)
    assert cleaner.clean("BUY NOW today") == "[PROMO] today"
    assert cleaner.clean("buy now https://example.com") == "[PROMO] [LINK]"
    assert cleaner.violates("BUY NOW today") is True
    assert cleaner.violation_names("BUY NOW today") == {"[PROMO]"}
    assert cleaner.clean(cleaner.clean("buy now")) == "[PROMO]"


def test_token_ruleset_supports_multiple_patterns_per_token():
    ruleset = RuleSet({"[BAD]": [r"\bfoo\b", r"\bbar\b"]})
    cleaner = TextCleaner(ruleset=ruleset, mask_ruleset=True)
    assert cleaner.clean("foo and bar") == "[BAD] and [BAD]"
    assert cleaner.violation_tokens("foo and bar") == {"[BAD]"}
    assert cleaner.violates("foo") is True
    assert cleaner.violates("baz") is False


def test_token_ruleset_masking_runs_after_links_emails_and_mentions():
    ruleset = RuleSet({"[SPAM]": [r"https?://\S+", r"nigger"]})
    cleaner = TextCleaner(ruleset=ruleset, mask_ruleset=True)
    assert cleaner.clean("nigger@example.com") == LINK_TOKEN
    assert cleaner.clean("https://example.com/nigger") == LINK_TOKEN
    assert cleaner.clean("[nigger](https://example.com)") == "[[SPAM]]([LINK])"
    assert cleaner.clean("hello nigger") == "hello [SPAM]"


def test_mask_ruleset_and_mask_slurs_are_independent_switches():
    custom = RuleSet({"[PROMO]": r"\bbuy now\b"})
    assert TextCleaner(ruleset=custom).clean("buy now") == "buy now"
    assert TextCleaner(ruleset=custom, mask_ruleset=True).clean("buy now") == "[PROMO]"
    assert TextCleaner(ruleset=custom, mask_slurs=True).clean("buy now") == "buy now"
    assert TextCleaner(ruleset=custom, mask_slurs=True).clean("nigger") == SLUR_TOKEN
    assert TextCleaner(ruleset=custom, mask_slurs=True, mask_ruleset=True).clean("buy now nigger") == ("[PROMO] [slur]")
    assert TextCleaner(mask_ruleset=True).clean("nigger") == SLUR_TOKEN


def test_compiled_case_sensitive_token_rule_keeps_its_flags_when_cleaning():
    ruleset = RuleSet({"[CASE]": re.compile(r"Foo")})
    cleaner = TextCleaner(ruleset=ruleset, mask_ruleset=True)
    assert cleaner.clean("foo Foo") == "foo [CASE]"


def test_token_ruleset_masking_is_idempotent_even_when_token_matches_pattern():
    ruleset = RuleSet({"[BAD]": r"\bbad\b"})
    cleaner = TextCleaner(ruleset=ruleset, mask_ruleset=True)
    once = cleaner.clean("bad")
    assert once == "[BAD]"
    assert cleaner.clean(once) == once


def test_violates_checks_raw_and_normalized_evasions():
    cleaner = TextCleaner()
    for text in ("ni\ufe0f\ufe0fa", "n\u3164igger", "n\u0301igger", "n\u200bigger"):
        assert cleaner.violates(text) is True
        assert cleaner.violation_names(text) == {SLUR_TOKEN}


def test_violates_checks_full_row_beyond_the_clean_cap():
    cleaner = TextCleaner()
    assert len("a" * 4500 + " nigger") > MAX_TEXT_LENGTH
    assert cleaner.violates("a" * 4500 + " nigger") is True
    assert cleaner.violation_names("a" * 4500 + " nigger") == {SLUR_TOKEN}


def test_violates_does_not_check_the_masked_output():
    cleaner = TextCleaner(mask_slurs=True)
    cleaned = cleaner.clean("nigger")
    assert cleaned == SLUR_TOKEN
    assert cleaner.violates(cleaned) is False


def test_ruleset_supports_case_sensitivity_and_compiled_patterns():
    sensitive = RuleSet({"case": r"Foo"}, ignore_case=False)
    assert sensitive.matching_names("foo Foo") == {"case"}
    compiled = RuleSet({"n": re.compile(r"\bn\d+\b")})
    assert compiled.matches("n123") is True
    assert compiled.matches("N123") is False


def test_ruleset_validation_and_input_type_checks():
    assert len(SLUR_RULESET) == 1
    assert SLUR_RULESET.names == (SLUR_TOKEN,)
    assert SLUR_RULESET.tokens == (SLUR_TOKEN,)
    assert len(SLUR_RULESET.rules[0][1]) == 7
    assert bool(SLUR_RULESET) is True
    assert bool(RuleSet()) is False
    with pytest.raises(ValueError):
        RuleSet({"": r"x"})
    with pytest.raises(TypeError):
        RuleSet({"bad": 123})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        RuleSet({"[bad]": [123]})  # type: ignore[list-item]
    with pytest.raises(TypeError):
        TextCleaner(ruleset=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TextCleaner().violates(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TextCleaner().violation_names(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text",
    [
        "bitch",
        "bitches",
        "b1tch",
        "dyke",
        "dykes",
        "d1ke",
        "schizo",
        "midget",
        "m1dget",
    ],
)
def test_tier_1_low_slurs_use_low_token_and_do_not_match_severe(text):
    cleaner = TextCleaner(ruleset=SLUR_TIER_RULESET, mask_ruleset=True)
    assert cleaner.clean(text) == SLUR_LOW_TOKEN
    assert cleaner.violation_names(text) == {SLUR_LOW_TOKEN}
    assert TextCleaner(ruleset=SLUR_TIER_2_RULESET).violates(text) is False
    assert TextCleaner(ruleset=SLUR_TIER_1_RULESET).violates(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "fag",
        "faggot",
        "f4ggot",
        "tranny",
        "trannie",
        "tr4nny",
        "nigger",
        "n1gga",
        "ni g g a",
        "ni\ufe0f\ufe0fa",
        "r3tarded",
        "retard",
        "chink",
        "ching chong",
        "chigga",
    ],
)
def test_tier_2_severe_slurs_use_severe_token_and_do_not_match_low(text):
    cleaner = TextCleaner(ruleset=SLUR_TIER_RULESET, mask_ruleset=True)
    assert cleaner.clean(text) == SLUR_SEVERE_TOKEN
    assert cleaner.violation_names(text) == {SLUR_SEVERE_TOKEN}
    assert TextCleaner(ruleset=SLUR_TIER_1_RULESET).violates(text) is False
    assert TextCleaner(ruleset=SLUR_TIER_2_RULESET).violates(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Homo sapiens",
        "Japanese",
        "Pakistani",
        "spice",
        "spicy",
        "raccoon",
        "dike",
        "snigger",
        "niggardly",
        "mustard",
        "Tardis",
        "phage",
        "retardation",
        "night",
    ],
)
def test_tiered_slurs_leave_benign_lookalikes_untouched(text):
    cleaner = TextCleaner(ruleset=SLUR_TIER_RULESET, mask_ruleset=True)
    assert cleaner.clean(text) == text
    assert cleaner.violates(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "lesbo",
        "homo",
        "honky",
        "spaz",
        "spazzing",
        "sperg",
        "kike",
        "spic",
        "spick",
        "paki",
        "gook",
        "coon",
        "coonass",
        "wetback",
        "beaner",
        "raghead",
        "towelhead",
        "redskin",
        "squaw",
        "jap",
        "wog",
        "curry muncher",
        "nappy-head",
    ],
)
def test_tiered_rulesets_only_include_requested_terms(text):
    cleaner = TextCleaner(ruleset=SLUR_TIER_RULESET, mask_ruleset=True)
    assert cleaner.clean(text) == text
    assert cleaner.violates(text) is False


def test_tiered_slur_presets_are_exported_from_top_level():
    import mezzoguard

    assert mezzoguard.SLUR_TIER_1_RULESET is SLUR_TIER_1_RULESET
    assert mezzoguard.SLUR_TIER_2_RULESET is SLUR_TIER_2_RULESET
    assert mezzoguard.SLUR_TIER_RULESET is SLUR_TIER_RULESET
    assert mezzoguard.SLUR_TIERS is SLUR_TIERS
    assert mezzoguard.SLUR_LOW_TOKEN == SLUR_LOW_TOKEN
    assert mezzoguard.SLUR_SEVERE_TOKEN == SLUR_SEVERE_TOKEN
    assert mezzoguard.SLUR_TIER_ORDER == SLUR_TIER_ORDER
    assert mezzoguard.slur_ruleset is slur_ruleset


def test_min_tier_ruleset_selection():
    assert SLUR_TIER_ORDER == ("low", "severe")
    assert slur_ruleset() is SLUR_TIER_RULESET
    assert slur_ruleset("low") is SLUR_TIER_RULESET
    assert slur_ruleset("high") is SLUR_TIER_2_RULESET
    high = TextCleaner(ruleset=slur_ruleset("high"), mask_ruleset=True)
    assert high.clean("bitch n1gga") == "bitch [slur:severe]"
    with pytest.raises(ValueError):
        slur_ruleset("severe")
    with pytest.raises(ValueError):
        slur_ruleset("medium")


def test_min_tier_ruleset_selects_flagging_floor():
    low = TextCleaner(ruleset=slur_ruleset("low"))
    high = TextCleaner(ruleset=slur_ruleset("high"))
    # Tier 1 low terms are included from low upward, but not for high-only.
    for text in ("bitch", "dyke", "schizo", "midget"):
        assert low.violates(text) is True
        assert high.violates(text) is False
        assert low.violation_names(text) == {SLUR_LOW_TOKEN}
        assert high.violation_names(text) == set()
    # Tier 2 severe terms are included for both thresholds.
    for text in ("n1gga", "faggot", "trannie", "chink", "ching chong", "chigga"):
        assert low.violates(text) is True
        assert high.violates(text) is True
        assert low.violation_names(text) == {SLUR_SEVERE_TOKEN}
        assert high.violation_names(text) == {SLUR_SEVERE_TOKEN}
    mixed = "bitch and n1gga"
    assert low.violation_names(mixed) == {SLUR_LOW_TOKEN, SLUR_SEVERE_TOKEN}
    assert high.violation_names(mixed) == {SLUR_SEVERE_TOKEN}
    assert high.violation_tokens(mixed) == {SLUR_SEVERE_TOKEN}
    assert high.violates("ni\ufe0f\ufe0fa") is True
    with pytest.raises(TypeError):
        high.violates(None)  # type: ignore[arg-type]


def test_tiered_slur_rulesets_compose_and_are_idempotent():
    cleaner = TextCleaner(ruleset=SLUR_TIER_RULESET, mask_ruleset=True)
    mixed = "hello bitch and n1gga plus ching chong"
    expected = f"hello {SLUR_LOW_TOKEN} and {SLUR_SEVERE_TOKEN} plus {SLUR_SEVERE_TOKEN}"
    assert cleaner.clean(mixed) == expected
    assert cleaner.clean(expected) == expected
    assert cleaner.violation_names(mixed) == {SLUR_LOW_TOKEN, SLUR_SEVERE_TOKEN}
    assert SLUR_TIERS == {"low": SLUR_TIER_1_RULESET, "severe": SLUR_TIER_2_RULESET}
    assert SLUR_TIER_RULESET.names == (SLUR_LOW_TOKEN, SLUR_SEVERE_TOKEN)
    assert len(SLUR_TIER_RULESET) == 2
    assert len(SLUR_TIER_1_RULESET) == 1
    assert len(SLUR_TIER_1_RULESET.rules[0][1]) == 4
    assert len(SLUR_TIER_2_RULESET) == 1
    assert len(SLUR_TIER_2_RULESET.rules[0][1]) == 7
    # The legacy flat preset stays available and unchanged.
    assert len(SLUR_RULESET.rules[0][1]) == 7
    assert TextCleaner(mask_slurs=True).clean("bitch") == "bitch"


def test_mentions_inside_code_fences_are_still_masked(discord):
    assert discord.clean("```\n@here\n```") == "``` @mass ```"


# ---------------------------------------------------------------------------
# Discord
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<@123456789012345678>", USER_MENTION_TOKEN),
        ("<@!123456789012345678>", USER_MENTION_TOKEN),
        ("<@&987654321098765432>", USER_MENTION_TOKEN),
        ("<#555555555555555555>", CHANNEL_TOKEN),
        ("@here", MASS_PING_TOKEN),
        ("@everyone", MASS_PING_TOKEN),
        ("@HERE", MASS_PING_TOKEN),
        ("@EveryOne", MASS_PING_TOKEN),
        ("＠everyone", MASS_PING_TOKEN),
        ("@everyone123", "@everyone123"),
        ("<:smile:123456789012345678>", EMOJI_TOKEN),
        ("<a:partyparrot:123456789012345678>", EMOJI_TOKEN),
        ("https://discord.gg/abcd", LINK_TOKEN),
        ("https://discord.com/channels/1/2", LINK_TOKEN),
    ],
)
def test_discord_masking(discord, text, expected):
    assert discord.clean(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "<t:1700000000:R>",
        "</ban:123456789012345678>",
        "<id:123456789012345678>",
        "<id:foo>",
        "||spoiler||",
    ],
)
def test_discord_excluded_markup_is_preserved(discord, text):
    assert discord.clean(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<foo:@everyone>", "<foo:@mass>"),
        ("<foo:https://evil.com>", "<foo:[LINK]>"),
        ("<abc:def:https://evil.com>", "<abc:def:[LINK]>"),
        ("<id:foo:@everyone>", "<id:foo:@mass>"),
        ("<id:foo:<@123>>", "<id:foo:@ping>"),
    ],
)
def test_unknown_angle_markup_does_not_hide_tokens(discord, text, expected):
    assert discord.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<:a-b:123>", EMOJI_TOKEN),
        ("<:a+b:123>", EMOJI_TOKEN),
        ("<:party:abc>", EMOJI_TOKEN),
        ("<:x:>", EMOJI_TOKEN),
        ("<a:party:abc>", EMOJI_TOKEN),
    ],
)
def test_malformed_custom_emoji_is_consumed_whole(discord, text, expected):
    assert discord.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("`https://example.com`", "`[LINK]`"),
        ("**https://example.com**", "**[LINK]**"),
        ("*https://example.com*", "*[LINK]*"),
        ("~~https://example.com~~", "~~[LINK]~~"),
        ("||https://example.com||", "||[LINK]||"),
        ("see **https://example.com** next", "see **[LINK]** next"),
        ("https://example.com。", "[LINK]。"),
        ("https://example.com、", "[LINK]、"),
        ("https://example.com」", "[LINK]」"),
        ("https://example.com』", "[LINK]』"),
        ("https://example.com】", "[LINK]】"),
        ("https://example.com—", "[LINK]—"),
        ("see https://example.com。 next", "see [LINK]。 next"),
    ],
)
def test_url_trailing_delimiters_and_punctuation_are_preserved(generic, text, expected):
    assert generic.clean(text) == expected


def test_discord_bare_mentions_are_left_alone(discord):
    assert discord.clean("@user #general") == "@user #general"


# ---------------------------------------------------------------------------
# Reddit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("u/Some_User", USER_MENTION_TOKEN),
        ("/u/Some_User", USER_MENTION_TOKEN),
        ("U/Some_User", USER_MENTION_TOKEN),
        ("r/python", CHANNEL_TOKEN),
        ("/r/PythonTricks", CHANNEL_TOKEN),
        ("R/Python", CHANNEL_TOKEN),
        ("https://www.reddit.com/u/foo", LINK_TOKEN),
        ("https://www.reddit.com/r/python/comments/abc", LINK_TOKEN),
        ("https://example.com/u/foo", LINK_TOKEN),
        ("notu/name", "notu/name"),
        ("u/name/extra", "u/name/extra"),
        ("example.com/u/name", "example.com/u/name"),
        ("_u/foo_", "_@ping_"),
        ("@name", "@name"),
        ("> quoted text", "> quoted text"),
    ],
)
def test_reddit_masking(reddit, text, expected):
    assert reddit.clean(text) == expected


# ---------------------------------------------------------------------------
# Twitter / X
# ---------------------------------------------------------------------------


def test_twitter_mentions_are_case_insensitive(twitter):
    assert twitter.clean("@Alice and @alice") == "@ping and @ping"


def test_twitter_hashtags_and_cashtags_survive(twitter):
    assert twitter.clean("#Python $AAPL") == "#Python $AAPL"


def test_twitter_email_becomes_a_link(twitter):
    assert twitter.clean("contact foo@example.com") == "contact [LINK]"


def test_twitter_doubled_at_sign_is_untouched(twitter):
    assert twitter.clean("@@user") == "@@user"


def test_twitter_markdown_wrapped_handle(twitter):
    assert twitter.clean("_@alice_") == "_@ping_"


def test_twitter_urls_are_masked_before_mentions(twitter):
    assert twitter.clean("https://x.com/@user") == "[LINK]"
    assert twitter.clean("https://t.co/abcd") == "[LINK]"


# ---------------------------------------------------------------------------
# Auto cleaner
# ---------------------------------------------------------------------------


def test_auto_cleans_all_platforms_in_one_pass(auto):
    text = "<@123> @everyone u/foo r/bar @user foo@bar.com https://x.com/@bob :nope: <:party:123>"
    assert auto.clean(text) == "@ping @mass @ping #chat @ping [LINK] [LINK] :emoji: :emoji:"


def test_auto_uses_most_specific_rule_order(auto):
    assert auto.clean("<@123> @here @user") == "@ping @mass @ping"


def test_auto_preserves_discord_protected_markup(auto):
    assert auto.clean("<id:foo> <t:1700000000:R> </cmd:u/foo>") == "<id:foo> <t:1700000000:R> </cmd:u/foo>"
    assert auto.clean("<id:foo:@user>") == "<id:foo:@ping>"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("_https://example.com_", "_[LINK]_"),
        ("__https://example.com__", "__[LINK]__"),
        ("_www.example.com_", "_[LINK]_"),
        ("_foo@example.com_", "_[LINK]_"),
        ("foo@example.com_", "[LINK]_"),
        ("_@everyone_", "_@mass_"),
        ("__@everyone__", "__@mass__"),
        ("_@here_", "_@mass_"),
        ("xhttps://example.com", "x[LINK]"),
        ("foohttp://example.com", "foo[LINK]"),
        ("a_www.example.com", "a_[LINK]"),
        ("@every\ufe0fone", MASS_PING_TOKEN),
        ("@every\u0301one", MASS_PING_TOKEN),
        ("@every\u0338one", MASS_PING_TOKEN),
        ("@every\u3164one", MASS_PING_TOKEN),
        ("@every\u115fone", MASS_PING_TOKEN),
        ("@every\uffa0one", MASS_PING_TOKEN),
        ("@every\u2800one", MASS_PING_TOKEN),
        ("<@123\ufe0f>", USER_MENTION_TOKEN),
        ("n\u3164igger", "nigger"),
    ],
)
def test_markdown_boundaries_and_mention_evasions(discord, text, expected):
    assert discord.clean(text) == expected


def test_auto_is_idempotent(auto):
    text = "<@123> @here u/foo r/bar @user foo@bar.com https://x.com/@bob :nope: <:party:123> <id:foo:@user>"
    once = auto.clean(text)
    assert auto.clean(once) == once


def test_clean_auto_and_factory():
    assert clean_auto("@here") == MASS_PING_TOKEN
    assert isinstance(get_cleaner("auto"), AutoCleaner)
    assert isinstance(get_cleaner("all"), AutoCleaner)


# ---------------------------------------------------------------------------
# Cross-platform behavior
# ---------------------------------------------------------------------------


def test_mention_inside_link_text_and_alt_text_is_masked(twitter):
    assert twitter.clean("[hi @user](https://example.com)") == "[hi @ping]([LINK])"
    assert twitter.clean("![alt @user](https://example.com/x.png)") == "![alt @ping]([LINK])"


def test_discord_mention_inside_link_text_is_masked(discord):
    assert discord.clean("[hi <@123>](https://example.com)") == "[hi @ping]([LINK])"
    assert discord.clean("![alt <@&456>](https://example.com/x.png)") == "![alt @ping]([LINK])"


def test_clock_times_and_numeric_shortcodes_are_not_mangled(generic):
    assert generic.clean("12:30 12:30:45 :100:") == "12:30 12:30:45 :100:"


def test_known_and_unknown_shortcodes(generic):
    assert generic.clean(":smile:") == ":smile:"
    assert generic.clean(":blobcat_wave:") == EMOJI_TOKEN
    assert generic.clean(":not-a-real-emoji:") == EMOJI_TOKEN


def test_shortcode_table_is_always_applied():
    cleaner = DiscordCleaner()
    assert cleaner.clean(":smile: :whatever: <:custom:123>") == ":smile: :emoji: :emoji:"


@pytest.mark.parametrize(
    "emoji",
    [
        "👨\u200d👩\u200d👧\u200d👦",
        "👨🏽\u200d👩🏽\u200d👧🏽",
        "👩🏽\u200d🚀",
        "🇺🇸",
        "🏴\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f",
        "👍🏽",
        "1\ufe0f\u20e3",
        "❤\ufe0f",
    ],
)
def test_unicode_emoji_survive_byte_identical(generic, emoji):
    assert generic.clean(emoji) == emoji


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


def test_no_platform_markup_or_url_leakage(discord):
    text = (
        "https://example.com/@user www.example.com "
        "<@123> <@!123> <@&123> <#123> <:smile:123> <a:party:123> @everyone @here"
    )
    output = discord.clean(text)
    for leaked in ("http", "www.", "<@", "<#", "<:", "<a:", "@everyone", "@here"):
        assert leaked not in output


def test_no_reddit_reference_leakage(reddit):
    output = reddit.clean("u/foo /u/bar r/baz /r/qux")
    assert "u/" not in output
    assert "r/" not in output


def test_only_permitted_tokens_are_emitted():
    text = "https://example.com <@123> <@&123> <#123> <:smile:123> @here :blobcat: foo@example.com nigger"
    output = DiscordCleaner(mask_slurs=True).clean(text)
    found = set(re.findall(r"\[LINK\]|\[slur\]|@ping|@mass|#chat|:emoji:", output))
    assert found <= {
        LINK_TOKEN,
        SLUR_TOKEN,
        USER_MENTION_TOKEN,
        MASS_PING_TOKEN,
        CHANNEL_TOKEN,
        EMOJI_TOKEN,
    }


def test_link_token_is_never_nested(generic):
    output = generic.clean("https://a.example/https://b.example")
    assert output == LINK_TOKEN
    assert output.count(LINK_TOKEN) == 1

    output = generic.clean("[a](https://example.com)")
    assert output == "[a]([LINK])"
    assert output.count(LINK_TOKEN) == 1


@pytest.mark.parametrize(
    "cleaner",
    [
        TextCleaner(),
        AutoCleaner(),
        DiscordCleaner(),
        RedditCleaner(),
        TwitterCleaner(),
    ],
)
def test_masking_is_idempotent(cleaner):
    text = (
        "  <@123> <@!456> <@&789> <#555> @here @everyone @user #general "
        "u/foo /u/bar r/baz /r/qux [docs](https://example.com) "
        "![alt](https://example.com/a.png) <https://x> foo@example.com "
        ":smile: :blobcat: <:custom:123> <a:party:456> "
        "👨\u200d👩\u200d👧\u200d👦 🇺🇸 👍🏽 12:30:45 nigger  "
    )
    once = cleaner.clean(text)
    assert cleaner.clean(once) == once


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<@1>\u0301", USER_MENTION_TOKEN),
        ("<@!1>\u0301", USER_MENTION_TOKEN),
        ("<@&1>\u0301", USER_MENTION_TOKEN),
        ("<@1>\u0307", USER_MENTION_TOKEN),
        ("<@1>\u0327", USER_MENTION_TOKEN),
        ("<#1>\u0307", CHANNEL_TOKEN),
        ("@everyone\u200b\u0301", MASS_PING_TOKEN),
        ("[<@1>\u0301](https://x.com)", "[@ping]([LINK])"),
    ],
)
def test_combining_marks_after_generated_tokens_are_normalized_and_idempotent(discord, text, expected):
    output = discord.clean(text)
    assert output == expected
    assert unicodedata.is_normalized("NFKC", output)
    assert discord.clean(output) == output


@pytest.mark.parametrize(
    "text",
    [
        "x" * 3999 + "@everyone",
        "x" * 3989 + " <@1234567890>",
        "x" * 3997 + " **@everyone**",
        "x" * 3998 + "👨\u200d👩\u200d👧\u200d👦",
        "x" * 3997 + " :blobcat:",
    ],
)
def test_cap_does_not_split_tokens_markup_or_emoji(discord, text):
    output = discord.clean(text)
    assert len(output) <= MAX_TEXT_LENGTH
    assert "<@" not in output
    assert "@everyone" not in output
    assert output.endswith(":") is False
    assert output.endswith("@") is False
    assert output.endswith("**") is False
    assert "\u200d" not in output
    assert discord.clean(output) == output


def test_output_is_capped_without_splitting_tokens(discord):
    output = discord.clean(":zz:" * 1000)
    assert output == EMOJI_TOKEN * 571
    assert len(output) <= MAX_TEXT_LENGTH


def test_output_is_capped_without_splitting_slur_token():
    output = TextCleaner(mask_slurs=True).clean("a" * 3995 + " nigger")
    assert len(output) <= MAX_TEXT_LENGTH
    assert SLUR_TOKEN not in output
    assert output.endswith("[") is False
    assert TextCleaner().clean(output) == output


def test_masking_is_deterministic():
    text = "a\u200db https://example.com [x](https://y) <@1> @here :blobcat:"
    cleaner = DiscordCleaner()
    first = cleaner.clean(text)
    assert cleaner.clean(text) == first
    assert DiscordCleaner().clean(text) == first


def test_normalization_and_links_are_platform_independent():
    text = "  Foo\u200bBar  https://example.com. foo@example.com :blobcat:  "
    expected = TextCleaner().clean(text)
    assert DiscordCleaner().clean(text) == expected
    assert RedditCleaner().clean(text) == expected
    assert TwitterCleaner().clean(text) == expected


def test_input_is_capped_before_masking(discord):
    assert len(discord.clean("x" * (MAX_TEXT_LENGTH + 100))) == MAX_TEXT_LENGTH

    # A mention before the cap is masked; content after the cap is dropped.
    text = "a" * (MAX_TEXT_LENGTH - 10) + "<@123>" + "b" * 100
    assert discord.clean(text) == "a" * (MAX_TEXT_LENGTH - 10) + "@ping" + "b" * 4

    # Normalization can expand the text, so the cap is applied again before masking.
    expanded = TextCleaner().clean("ﬁ" * MAX_TEXT_LENGTH)
    assert len(expanded) == MAX_TEXT_LENGTH
    assert "ﬁ" not in expanded


def test_input_type_is_checked():
    with pytest.raises(TypeError):
        TextCleaner().clean(None)  # type: ignore[arg-type]


def test_factory_and_convenience_functions():
    assert clean_discord("@here") == MASS_PING_TOKEN
    assert clean_reddit("r/python") == CHANNEL_TOKEN
    assert clean_twitter("@user") == USER_MENTION_TOKEN
    assert clean_text("<@123>", "discord") == USER_MENTION_TOKEN
    assert isinstance(get_cleaner("x"), TwitterCleaner)
    with pytest.raises(ValueError):
        get_cleaner("myspace")


# ---------------------------------------------------------------------------
# Niche bypass attempts: trigger gaps, shielding, and token-prefix guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "example[dot]com",
        "example[DOT]com/path",
        "localhost",
        "localhost/admin",
        "localhost:8000/admin",
        "<localhost>",
    ],
)
def test_dot_word_and_bare_localhost_are_preserved(text):
    # Bare scheme-less hosts/localhost are not clickable links on most sites.
    assert TextCleaner().clean(text) == text
    assert TextCleaner().clean(f"go {text} now") == f"go {text} now"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("</x:https://evil.com>", f"</x:{LINK_TOKEN}>"),
        ("</foo:@everyone>", f"</foo:{MASS_PING_TOKEN}>"),
        ("</x:foo@bar.com>", f"</x:{LINK_TOKEN}>"),
    ],
)
def test_protected_slash_markup_cannot_shield_urls_or_mentions(discord, text, expected):
    assert discord.clean(text) == expected


@pytest.mark.parametrize("text", ["</ban:123>", "</cmd:u/foo>", "<id:foo>", "<t:1700:R>"])
def test_protected_slash_markup_still_preserved(discord, text):
    assert discord.clean(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("foo@ping.com", LINK_TOKEN),
        ("foo@massive.com", LINK_TOKEN),
        ("foo@example.com@ping.com", LINK_TOKEN),
        ("foo@example.com@evil.com", LINK_TOKEN),
        ("foo@example.com@", f"{LINK_TOKEN}@"),
    ],
)
def test_emails_with_token_word_domains_are_masked(text, expected):
    assert TextCleaner().clean(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "ws://example.com/socket",
        "wss://example.com",
        "ssh://git@example.com/repo",
        "git://example.com/repo",
        "file:///etc/passwd",
        "chrome://settings",
        "javascript:alert(1)",
        "data:text/html;base64,abcd",
        "vbscript:msgbox",
        "<ws://example.com/x>",
        "<javascript:alert(1)>",
    ],
)
def test_generic_and_dangerous_schemes_are_masked(text):
    cleaner = TextCleaner()
    assert cleaner.clean(text) == LINK_TOKEN
    assert cleaner.clean(cleaner.clean(text)) == LINK_TOKEN


@pytest.mark.parametrize("text", ["tel:+15551234", "note: this thing", "12:30:45"])
def test_whitelisted_non_link_schemes_are_preserved(text):
    assert TextCleaner().clean(text) == text


# ---------------------------------------------------------------------------
# Niche bypass attempts: handle shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["@pingpong", "@massiveuser"])
def test_twitter_handles_starting_with_token_words_are_masked(twitter, text):
    assert twitter.clean(text) == USER_MENTION_TOKEN


@pytest.mark.parametrize("text", ["@ping", "@mass", "@ping!", "@ping_"])
def test_twitter_emitted_tokens_themselves_are_preserved(twitter, text):
    assert twitter.clean(text) == text


@pytest.mark.parametrize("text", ["@" + "a" * 16, "@" + "a" * 20])
def test_twitter_overlong_handles_are_masked(twitter, text):
    assert twitter.clean(text) == USER_MENTION_TOKEN


@pytest.mark.parametrize(
    ("cleaner_text", "expected"),
    [
        ("@alice@bob", USER_MENTION_TOKEN),
        ("@alice@bob@carol", USER_MENTION_TOKEN),
    ],
)
def test_twitter_separator_free_at_chains_are_masked_whole(twitter, cleaner_text, expected):
    assert twitter.clean(cleaner_text) == expected


@pytest.mark.parametrize(
    ("cleaner", "text", "expected"),
    [
        ("discord", "@everyone@here", MASS_PING_TOKEN),
        ("discord", "@here@everyone", MASS_PING_TOKEN),
        ("auto", "@everyone@user", MASS_PING_TOKEN),
    ],
)
def test_mass_ping_chains_are_masked_whole(cleaner, text, expected):
    assert get_cleaner(cleaner).clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("u/" + "a" * 33, USER_MENTION_TOKEN),
        ("r/" + "a" * 40, CHANNEL_TOKEN),
    ],
)
def test_reddit_overlong_names_are_masked(reddit, text, expected):
    assert reddit.clean(text) == expected


# ---------------------------------------------------------------------------
# Niche bypass attempts: slur spacing, separators, repeats, boundaries
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tier_masked():
    return TextCleaner(ruleset=SLUR_TIER_RULESET, mask_ruleset=True)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("_nigger_", f"_{SLUR_SEVERE_TOKEN}_"),
        ("__nigger__", f"__{SLUR_SEVERE_TOKEN}__"),
        ("my_nigger_friend", f"my_{SLUR_SEVERE_TOKEN}_friend"),
        ("nigger_", f"{SLUR_SEVERE_TOKEN}_"),
        ("_bitch_", f"_{SLUR_LOW_TOKEN}_"),
    ],
)
def test_slurs_are_masked_inside_underscore_delimiters(tier_masked, text, expected):
    # Underscore is a regex word character, so a plain \b boundary misses
    # these; Markdown _/__ wrapping must not shield a slur.
    assert tier_masked.clean(text) == expected
    assert tier_masked.violates(text) is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("n i g g e r", SLUR_SEVERE_TOKEN),
        ("n-i-g-g-e-r", SLUR_SEVERE_TOKEN),
        ("n_i_g_g_e_r", SLUR_SEVERE_TOKEN),
        ("n i i g g e r", SLUR_SEVERE_TOKEN),
        ("f a g g o t", SLUR_SEVERE_TOKEN),
        ("f-a-g-g-o-t", SLUR_SEVERE_TOKEN),
        ("f f a g g o t", SLUR_SEVERE_TOKEN),
        ("r e t a r d", SLUR_SEVERE_TOKEN),
        ("r-e-t-a-r-d", SLUR_SEVERE_TOKEN),
        ("r e t a r d e d", SLUR_SEVERE_TOKEN),
        ("b i t c h", SLUR_LOW_TOKEN),
        ("b i i i t c h", SLUR_LOW_TOKEN),
        ("d y k e", SLUR_LOW_TOKEN),
        ("d y k e s", SLUR_LOW_TOKEN),
        ("t r a n n y", SLUR_SEVERE_TOKEN),
        ("m i d g e t", SLUR_LOW_TOKEN),
        ("c h i n k", SLUR_SEVERE_TOKEN),
        ("s c h i z o", SLUR_LOW_TOKEN),
    ],
)
def test_spaced_slur_spellings_are_masked_whole(tier_masked, text, expected):
    assert tier_masked.clean(text) == expected
    assert tier_masked.violates(text) is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("n--igger", SLUR_SEVERE_TOKEN),
        ("n..igger", SLUR_SEVERE_TOKEN),
        ("f--aggot", SLUR_SEVERE_TOKEN),
        ("f**ggot", SLUR_SEVERE_TOKEN),
        ("retard-ed", SLUR_SEVERE_TOKEN),
        ("n*gger", SLUR_SEVERE_TOKEN),
        ("n#gger", SLUR_SEVERE_TOKEN),
        ("n\u2011igger", SLUR_SEVERE_TOKEN),
        ("tran ny", SLUR_SEVERE_TOKEN),
        ("b*tch", SLUR_LOW_TOKEN),
        ("ch*nk", SLUR_SEVERE_TOKEN),
        ("sch*zo", SLUR_LOW_TOKEN),
    ],
)
def test_symbol_and_doubled_separators_in_slurs_are_masked(tier_masked, text, expected):
    assert tier_masked.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("niigger", SLUR_SEVERE_TOKEN),
        ("nigggger", SLUR_SEVERE_TOKEN),
        ("fagggot", SLUR_SEVERE_TOKEN),
        ("ffaggot", SLUR_SEVERE_TOKEN),
        ("biiiitch", SLUR_LOW_TOKEN),
        ("retardd", SLUR_SEVERE_TOKEN),
        ("trannyyy", SLUR_SEVERE_TOKEN),
        ("trannnny", SLUR_SEVERE_TOKEN),
        ("schizoo", SLUR_LOW_TOKEN),
    ],
)
def test_repeated_letter_slurs_are_masked(tier_masked, text, expected):
    assert tier_masked.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("b|tch", SLUR_LOW_TOKEN),
        ("m1dge7", SLUR_LOW_TOKEN),
        ("m@dget", SLUR_LOW_TOKEN),
        ("faqqot", SLUR_SEVERE_TOKEN),
        ("ni88er", SLUR_SEVERE_TOKEN),
        ("d|ke", SLUR_LOW_TOKEN),
    ],
)
def test_additional_leet_substitutions_are_masked(tier_masked, text, expected):
    assert tier_masked.clean(text) == expected


@pytest.mark.parametrize("text", ["midge", "china", "birch", "botch", "batch", "transect", "schism"])
def test_new_slur_spellings_leave_benign_lookalikes(tier_masked, text):
    assert tier_masked.clean(text) == text
    assert tier_masked.violates(text) is False


def test_dotted_slur_spelling_is_flagged_even_when_masked_as_domain(tier_masked):
    assert tier_masked.violates("ching.chong") is True
    assert tier_masked.violation_names("ching.chong") == {SLUR_SEVERE_TOKEN}
    # "chong" is not an allowlisted bare TLD, so the slur rules mask it.
    assert tier_masked.clean("ching.chong") == SLUR_SEVERE_TOKEN


def test_unassigned_codepoints_cannot_split_words(generic, discord):
    assert generic.clean("a\u0378b") == "ab"
    assert discord.clean("@every\u2065one") == MASS_PING_TOKEN
    masked = TextCleaner(mask_slurs=True)
    assert masked.clean("n\u0378igger") == SLUR_TOKEN
    assert masked.violates("n\u0378igger") is True


# ---------------------------------------------------------------------------
# Candidate-scan consistency and cap boundaries on long inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "example[dot]com",
        "localhost:8000/admin",
        "<localhost>",
        "ws://example.com/socket",
        "ssh://git@example.com/repo",
        "javascript:alert(1)",
        "data:text/html,hi",
        "chrome://settings",
        "file:///etc/passwd",
        "foo@ping.com",
        "foo@example.com@",
        "xhttps://example.com",
        "foohttp://example.com",
        "@alice@bob",
        "@" + "a" * 20,
        "u/" + "a" * 40,
        "</x:https://evil.com>",
        "[docs](ws://example.com)",
        "[x](javascript:alert(1))",
        "https://example.com/@user",
        '"foo bar"@example.com',
        "</cmd:u/foo> <id:foo> <t:1700000000:R>",
        "example .com",
        "example. com",
        "foo@exam..ple.com",
        "@example.com",
        ":blob:notarealemoji:",
        "<@123 >",
        "<@123abc>",
        "<:smile:123",
    ],
)
def test_candidate_scan_matches_short_scan_on_long_text(auto, text):
    # Texts at/above the candidate-scan length take the position-indexed path;
    # it must reproduce the single combined-regex scan exactly.
    short = auto.clean(text)
    padded = auto.clean("x " * 200 + text)
    assert padded[len("x " * 200) :] == short


def test_long_custom_token_is_not_split_at_output_cap():
    token = "[VERYLONGCUSTOMTOKEN]"
    cleaner = TextCleaner(ruleset=RuleSet({token: r"\bx\b"}), mask_ruleset=True)
    output = cleaner.clean("x " * 3000)
    assert len(output) <= MAX_TEXT_LENGTH
    assert output.endswith(token)
    assert cleaner.clean(output) == output


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x" * 3999 + "\U0001f1fa\U0001f1f8", "x" * 3999),
    ],
)
def test_cap_drops_split_regional_indicator_pair(generic, text, expected):
    output = generic.clean(text)
    assert output == expected
    assert generic.clean(output) == output


def test_cap_drops_text_after_complete_regional_indicator_pair(generic):
    flag = "\U0001f1fa\U0001f1f8"
    output = generic.clean("x" * 3998 + flag + "x")
    assert len(output) <= MAX_TEXT_LENGTH
    assert output.endswith(flag)
    assert generic.clean(output) == output


def test_cap_cuts_partial_email_at_the_at_sign(discord):
    output = discord.clean("x" * 3995 + " foo@example.com")
    assert output == "x" * 3995 + " foo"
    assert discord.clean(output) == output


# ---------------------------------------------------------------------------
# Character-substitution attempts: look-alike glyphs from other scripts.
# Non-ASCII substitutions are written as \u escapes so the substituted
# codepoint is reviewable (the glyphs look identical to the ASCII letters).
# Cyrillic: а=\u0430 е=\u0435 о=\u043e р=\u0440 с=\u0441 у=\u0443 х=\u0445
# і=\u0456 ј=\u0458 ѕ=\u0455 һ=\u04bb к=\u043a м=\u043c г=\u0433 п=\u043f
# ѵ=\u0475 І=\u0406 Һ=\u04ba. Greek: α=\u03b1 ε=\u03b5 ι=\u03b9 κ=\u03ba
# ο=\u03bf ρ=\u03c1 τ=\u03c4 υ=\u03c5 γ=\u03b3.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Cyrillic look-alikes, one substitution at a time (and uppercase).
        ("n\u0456gger", SLUR_SEVERE_TOKEN),
        ("nigg\u0435r", SLUR_SEVERE_TOKEN),
        ("f\u0430ggot", SLUR_SEVERE_TOKEN),
        ("fagg\u043et", SLUR_SEVERE_TOKEN),
        ("b\u0456tch", SLUR_LOW_TOKEN),
        ("d\u0443ke", SLUR_LOW_TOKEN),
        ("dy\u043ae", SLUR_LOW_TOKEN),
        ("tr\u0430nny", SLUR_SEVERE_TOKEN),
        ("m\u0456dget", SLUR_LOW_TOKEN),
        ("\u043cidget", SLUR_LOW_TOKEN),
        ("\u0433eta\u0433d", SLUR_SEVERE_TOKEN),
        ("r\u0435tard", SLUR_SEVERE_TOKEN),
        ("\u0441hink", SLUR_SEVERE_TOKEN),
        ("\u0455chizo", SLUR_LOW_TOKEN),
        ("N\u0406GGER", SLUR_SEVERE_TOKEN),
        # Greek look-alikes.
        ("n\u03b9gger", SLUR_SEVERE_TOKEN),
        ("f\u03b1ggot", SLUR_SEVERE_TOKEN),
        ("fagg\u03bft", SLUR_SEVERE_TOKEN),
        ("nigg\u03bfr", SLUR_SEVERE_TOKEN),
        ("b\u03b9tch", SLUR_LOW_TOKEN),
        ("d\u03b3ke", SLUR_LOW_TOKEN),
        ("d\u03c5ke", SLUR_LOW_TOKEN),
        ("\u03c4ranny", SLUR_SEVERE_TOKEN),
        ("r\u03b5tard", SLUR_SEVERE_TOKEN),
        ("sch\u03b9zo", SLUR_LOW_TOKEN),
        ("ch\u03b9nk", SLUR_SEVERE_TOKEN),
        ("m\u03b9dget", SLUR_LOW_TOKEN),
        ("\u03f2hink", SLUR_SEVERE_TOKEN),
        # Small-cap / IPA look-alikes.
        ("\u0274\u026a\u0262\u0262\u1d07\u0280", SLUR_SEVERE_TOKEN),
        ("\u0299\u026a\u1d1b\u1d04\u029c", SLUR_LOW_TOKEN),
        ("\u1d05\u028f\u1d0b\u1d07", SLUR_LOW_TOKEN),
        ("\u1d1b\u0280\u1d00\u0274\u0274\u028f", SLUR_SEVERE_TOKEN),
        ("\u1d0d\u026a\u1d05\u0262\u1d07\u0074", SLUR_LOW_TOKEN),
        ("\u1d04\u029c\u026a\u0274\u1d0b", SLUR_SEVERE_TOKEN),
        ("\ua731\u1d04\u029c\u026a\u1d22\u1d0f", SLUR_LOW_TOKEN),
        ("f\u0251ggot", SLUR_SEVERE_TOKEN),
        ("f\u00e6ggot", SLUR_SEVERE_TOKEN),
        ("nigg\u00e6r", SLUR_SEVERE_TOKEN),
        ("fag\u0261ot", SLUR_SEVERE_TOKEN),
        ("\u0282chizo", SLUR_LOW_TOKEN),
        ("nigg\u0259", SLUR_SEVERE_TOKEN),
        ("\u0192aggot", SLUR_SEVERE_TOKEN),
        ("mi\u0501get", SLUR_LOW_TOKEN),
        # Cherokee / Armenian look-alikes, letter-shaped capitals/small forms.
        ("f\u13aaggot", SLUR_SEVERE_TOKEN),
        ("r\u13actard", SLUR_SEVERE_TOKEN),
        ("fagg\u13bet", SLUR_SEVERE_TOKEN),
        ("f\u0561ggot", SLUR_SEVERE_TOKEN),
        ("nigg\u0585r", SLUR_SEVERE_TOKEN),
        # Non-ASCII decimal digits standing in for leet digits.
        ("n\u0661gger", SLUR_SEVERE_TOKEN),
        ("n\u0967gger", SLUR_SEVERE_TOKEN),
        # Bracket-wrapped letters and forms NFKC already folds.
        ("(n)(i)(g)(g)(e)(r)", f"({SLUR_SEVERE_TOKEN})"),
        ("f(a)ggot", SLUR_SEVERE_TOKEN),
        ("ⓝⓘⓖⓖⓔⓡ", SLUR_SEVERE_TOKEN),
        ("𝐧𝐢𝐠𝐠𝐞𝐫", SLUR_SEVERE_TOKEN),
        ("\ufb00aggot", SLUR_SEVERE_TOKEN),
        ("n\u2170gger", SLUR_SEVERE_TOKEN),
    ],
)
def test_homoglyph_slur_substitutions_are_masked(tier_masked, text, expected):
    assert tier_masked.clean(text) == expected
    assert tier_masked.violates(text) is True


@pytest.mark.parametrize("text", ["@everyone", "@here", "@EveryOne", "@HERE", "＠everyone"])
def test_mass_pings_are_exact_text_matches(discord, text):
    assert discord.clean(text) == MASS_PING_TOKEN


@pytest.mark.parametrize(
    "text",
    [
        "@\u0435veryone",
        "@ev\u0435ryone",
        "@every\u043ene",
        "@\u04bbere",
        "@everyon\u0435",
        "@e\u0475eryone",
        "@eve\u0433yone",
        "@ever\u0443one",
        "@everyo\u043fe",
        "@every\u03bfne",
        "@\u1d07\u1d20\u1d07\u0280\u028f\u1d0f\u0274\u1d07",
        "@\u13acveryone",
        "@\u04baERE",
        "@every-one",
        "@every_one",
    ],
)
def test_mass_ping_lookalikes_and_separators_are_not_masked(discord, text):
    # Documented behavior: Discord mass pings are exact literal text only.
    assert discord.clean(text) == text


def test_dotted_mass_ping_spelling_is_not_a_mass_ping(discord):
    # Not an exact mass ping, and ".one" is not an allowlisted bare TLD.
    output = discord.clean("@e.v.e.r.y.o.n.e")
    assert output == "@e.v.e.r.y.o.n.e"
    assert MASS_PING_TOKEN not in output


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("@\u0430lice", USER_MENTION_TOKEN),
        ("@\u03b1lice", USER_MENTION_TOKEN),
        ("@\u0274ame", USER_MENTION_TOKEN),
        ("@b\u043eb", USER_MENTION_TOKEN),
        ("@u\u0455er", USER_MENTION_TOKEN),
        ("u/\u0430lice", USER_MENTION_TOKEN),
        ("u/\u03b1lice", USER_MENTION_TOKEN),
        ("r/\u03c1ython", CHANNEL_TOKEN),
    ],
)
def test_homoglyph_handles_are_masked(twitter, reddit, text, expected):
    cleaner = twitter if text.startswith("@") else reddit
    assert cleaner.clean(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "\u04bbttp://example.com",
        "htt\u03c1://example.com",
        "http://\u0435xample.com",
        "f\u043e\u043e@\u0435xample.com",
        "foo@exam\u03c1le.com",
        "<\u04bbttp://example.com>",
    ],
)
def test_homoglyph_urls_and_emails_are_masked(generic, text):
    assert generic.clean(text) == LINK_TOKEN


@pytest.mark.parametrize("text", ["\u0435xample.com", "example.c\u043em", "\u1d21\u1d21\u1d21.example.com"])
def test_bare_homoglyph_domains_are_preserved(generic, text):
    assert generic.clean(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<@\u0661\u0662\u0663>", USER_MENTION_TOKEN),
        ("<@\u0967\u0968\u0969>", USER_MENTION_TOKEN),
        ("<@¹²³>", USER_MENTION_TOKEN),
        ("<@\u24f5\u24f6>", USER_MENTION_TOKEN),
        ("<@&\u2776>", USER_MENTION_TOKEN),
        ("<#\u24f5>", CHANNEL_TOKEN),
    ],
)
def test_non_ascii_digit_ids_are_masked(discord, text, expected):
    assert discord.clean(text) == expected


@pytest.mark.parametrize(
    ("cleaner", "text", "expected"),
    [
        ("generic", ":blobc\u0430t:", EMOJI_TOKEN),
        ("generic", ":n\u043epe:", EMOJI_TOKEN),
        ("generic", ":sm\u0456le:", EMOJI_TOKEN),
        ("discord", "<:p\u0430rty:123>", EMOJI_TOKEN),
    ],
)
def test_homoglyph_shortcodes_are_consumed(cleaner, text, expected):
    assert get_cleaner(cleaner).clean(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Привет мир, это тест",
        "αβγ δευ zeta",
        "еорсхукмн",
        "Москва и Санкт-Петербург",
    ],
)
def test_lookalike_classes_do_not_transliterate_other_scripts(generic, text):
    assert generic.clean(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "\u04bbttp://example.com",
        "\u04bbttp:example.com",
        "@\u0430lice",
        "u/\u0430lice",
        "@\u0435veryone",
        ":blobc\u0430t:",
        "<@\u24f5\u24f6>",
        "r\u2044python",
        "\u3008@123\u3009",
        "example\u00b7com",
        "example&#46;com",
    ],
)
def test_homoglyph_patterns_match_on_long_text(auto, text):
    short = auto.clean(text)
    padded = auto.clean("x " * 200 + text)
    assert padded[len("x " * 200) :] == short


# ---------------------------------------------------------------------------
# Additional glyph coverage, broad separators, look-alike punctuation, and
# newly closed bypasses.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\u03b2itch", SLUR_LOW_TOKEN),
        ("f\u039bggot", SLUR_SEVERE_TOKEN),
        ("fagg\u03a6t", SLUR_SEVERE_TOKEN),
        ("\u03b7igger", SLUR_SEVERE_TOKEN),
        ("\u03a3chizo", SLUR_LOW_TOKEN),
        ("\u00a9hink", SLUR_SEVERE_TOKEN),
        ("n\u00a3gger", SLUR_SEVERE_TOKEN),
        ("n\u20acgger", SLUR_SEVERE_TOKEN),
        ("n3gger", SLUR_SEVERE_TOKEN),
        ("n\ue000igger", SLUR_SEVERE_TOKEN),
        ("n\U0001f44digger", SLUR_SEVERE_TOKEN),
        # Regional indicators and negative squared/circled letters.
        ("\U0001f1f3\U0001f1ee\U0001f1ec\U0001f1ec\U0001f1ea\U0001f1f7", SLUR_SEVERE_TOKEN),
        ("\U0001f17d\U0001f178\U0001f176\U0001f176\U0001f174\U0001f181", SLUR_SEVERE_TOKEN),
        # Digraphs.
        ("rnidget", SLUR_LOW_TOKEN),
        ("miclget", SLUR_LOW_TOKEN),
    ],
)
def test_extended_homoglyph_and_digraph_slur_substitutions(tier_masked, text, expected):
    assert tier_masked.clean(text) == expected
    assert tier_masked.violates(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "n&igger",
        "n%igger",
        "n+igger",
        "n=igger",
        "n~igger",
        "n^igger",
        "n?igger",
        "n,igger",
        "n;igger",
        "n:igger",
        "n'igger",
        'n"igger',
        "n<igger",
        "n>igger",
    ],
)
def test_punctuation_separators_in_slurs_are_masked(tier_masked, text):
    assert tier_masked.clean(text) == SLUR_SEVERE_TOKEN
    assert tier_masked.violates(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "u\u2215alice",
        "r\u2044python",
        "u\u29f8alice",
        "/u\u2215alice",
        "U\u2215Alice",
    ],
)
def test_reddit_slash_lookalikes_are_masked(reddit, text):
    expected = CHANNEL_TOKEN if "r" in text.lower()[:1] or text.lower().startswith("/r") else USER_MENTION_TOKEN
    assert reddit.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\u3008@123\u3009", USER_MENTION_TOKEN),
        ("\u27e8@123\u27e9", USER_MENTION_TOKEN),
        ("\u3008#456\u3009", CHANNEL_TOKEN),
        ("\u3008@&789\u3009", USER_MENTION_TOKEN),
        ("\u3008:party:123\u3009", EMOJI_TOKEN),
    ],
)
def test_discord_angle_bracket_lookalikes_are_masked(discord, text, expected):
    assert discord.clean(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "example\u00b7com",
        "example\u2022com",
        "example\u3002com",
        "example\u30fbcom",
        "example\uff61com",
        "example&#46;com",
        "example&#x2e;com",
        "example&#X2E;com",
        "example\uff0ecom",
    ],
)
def test_lookalike_and_entity_dots_in_bare_domains_are_preserved(generic, text):
    assert generic.clean(text) == unicodedata.normalize("NFKC", text)


def test_dotted_shortcode_name_is_consumed(generic):
    assert generic.clean(":blob.cat:") == EMOJI_TOKEN


def test_private_use_separator_slur_is_masked():
    cleaner = TextCleaner(mask_slurs=True)
    assert cleaner.clean("n\ue000igger") == SLUR_TOKEN
    assert cleaner.violates("n\ue000igger") is True


@pytest.mark.parametrize(
    "text",
    [
        "\u04bbttp:example.com",
        "htt\u03c1:example.com",
        "\u0458avascript:alert(1)",
        "d\u0430ta:text/html,hi",
    ],
)
def test_homoglyph_colon_schemes_are_masked(generic, text):
    assert generic.clean(text) == LINK_TOKEN


# ---------------------------------------------------------------------------
# Previously open bypasses (now masked).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("helloNiggerWorld", f"hello{SLUR_SEVERE_TOKEN}World"),
        ("nigger123", f"{SLUR_SEVERE_TOKEN}123"),
        ("123nigger", f"123{SLUR_SEVERE_TOKEN}"),
        ("NiggerWorld", f"{SLUR_SEVERE_TOKEN}World"),
    ],
)
def test_camelcase_and_digit_fused_slurs_are_masked(tier_masked, text, expected):
    assert tier_masked.clean(text) == expected
    assert tier_masked.violates(text) is True


@pytest.mark.parametrize("text", ["snigger", "SNIGGER", "niggardly", "snigger123", "helloNiggerhello"])
def test_camelcase_digit_boundaries_still_leave_benign_words(tier_masked, text):
    assert tier_masked.clean(text) == text
    assert tier_masked.violates(text) is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<@123 >", USER_MENTION_TOKEN),
        ("<@123abc>", USER_MENTION_TOKEN),
        ("<:smile:123", EMOJI_TOKEN),
    ],
)
def test_malformed_discord_angle_constructs_are_masked(discord, text, expected):
    assert discord.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("example .com", "example .com"),
        ("example. com", "example. com"),
        ("example..com", "example..com"),
        ("foo..example.com", "foo..example.com"),
        ("foo@exam..ple.com", LINK_TOKEN),
    ],
)
def test_spaced_or_double_dot_domains_only_mask_email_forms(generic, text, expected):
    assert generic.clean(text) == expected


def test_domain_after_at_without_local_part_is_preserved(generic):
    assert generic.clean("@example.com") == "@example.com"


@pytest.mark.parametrize(
    "text",
    [
        "Well. In the end",
        "well. in the end",
        "go home. work starts",
        "home. then",
        "etc. systems differ",
        "see ch. info",
        "I read this. online classes start tomorrow",
        "go. click here",
        "Use version 1. com",
        "e.g. online classes",
        "i.e. network setup",
    ],
)
def test_spaced_dot_does_not_mask_ordinary_sentences(generic, text):
    assert generic.clean(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "Niger",
        "niger",
        "NigerDelta",
        "NigerRiver",
        "Niger_Delta",
        "neighbor",
        "neighbors",
        "neigh",
        "neighs",
        "neighborly",
        "nigh",
        "nighs",
        "nigher",
        "nib",
        "nibs",
        "NibPointer",
        "neg",
        "NegValue",
        "FAQ",
        "FAQs",
        "FAQ2",
        "Feb",
        "FebRelease",
        "Feb2026",
        "fab",
        "fabless",
        "fah",
        "feh",
        "Nigeria",
        "Nigerian",
    ],
)
def test_common_english_lookalikes_are_not_masked_as_slurs(tier_masked, text):
    assert tier_masked.clean(text) == text
    assert tier_masked.violates(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "e.g. this works",
        "i.e. that",
        "U.S.A. and U.K.",
        "J.K. Rowling",
        "a.m. and p.m.",
        "Ph.D. thesis",
        "file.txt",
        "README.md",
        "main.py",
        "package.json",
        "styles.css",
        "node.js",
        "document.ation",
        "Niger.Delta",
        "Hello @john.doe",
    ],
)
def test_abbreviations_filenames_and_dotted_mentions_are_not_links(generic, text):
    assert generic.clean(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "key:value:extra",
        "foo:bar:baz",
        "chapter:section:part",
        "urn:isbn:0451450523",
    ],
)
def test_colon_separated_identifiers_are_not_shortcodes(generic, text):
    assert generic.clean(text) == text


def test_shared_colon_shortcodes_are_both_processed(generic):
    # ":blob:" is unknown and ":cat:" is a known gemoji; each becomes a token.
    assert generic.clean(":blob:cat:") == f"{EMOJI_TOKEN}:cat:"
    assert generic.clean(":blob:notarealemoji:") == f"{EMOJI_TOKEN}{EMOJI_TOKEN}"
    assert generic.clean(":smile:notarealemoji:") == f":smile:{EMOJI_TOKEN}"


def test_extra_letter_digraph_slur_is_masked(tier_masked):
    assert tier_masked.clean("clhink") == SLUR_SEVERE_TOKEN


def test_upside_down_slur_is_masked(tier_masked):
    assert tier_masked.clean("\u0279\u01dd66\u0131u") == SLUR_SEVERE_TOKEN


# ---------------------------------------------------------------------------
# Edge-case regressions: boundary idempotence, links, sanitizer, truncation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (":blobcat:https://x.com", f"{EMOJI_TOKEN}{LINK_TOKEN}"),
        ("alice@example.com:nope:", f"{LINK_TOKEN}{EMOJI_TOKEN}"),
        ("example.comhttps://x.com", f"example.com{LINK_TOKEN}"),
        ("example.commailto:x", f"example.com{LINK_TOKEN}"),
        ('a@b.co"x"@y.zz', f"{LINK_TOKEN}{LINK_TOKEN}"),
    ],
)
def test_adjacent_masking_boundaries_are_fixed_in_one_clean(generic, text, expected):
    output = generic.clean(text)
    assert output == expected
    assert generic.clean(output) == output


@pytest.mark.parametrize(
    "text",
    [
        "foo\u04bbttp:bar",
        "example[.]com-ws://x.com",
        "user@localhost.ws://secret",
        "example .com.\u0458avascript:alert(1)",
        "mai1to:xyz",
        'x"a\\"b"@example.com',
    ],
)
def test_candidate_scan_covers_all_scheme_and_email_starts(auto, text):
    short = auto.clean(text)
    padded = auto.clean("x " * 200 + text)
    assert padded[len("x " * 200) :] == short


def test_leet_mailto_and_confusable_colon_scheme_are_masked(generic):
    assert generic.clean("mai1to:xyz") == LINK_TOKEN
    assert generic.clean("ma\u0131lto:xyz") == LINK_TOKEN
    assert generic.clean("foo\u04bbttp:bar") == f"foo{LINK_TOKEN}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("o'brien@example.com", LINK_TOKEN),
        ("don't@example.com", LINK_TOKEN),
        ("foo@example .com", LINK_TOKEN),
        ("foo@example (.) com", LINK_TOKEN),
        ("foo@[IPv6:2001:db8::1]", LINK_TOKEN),
    ],
)
def test_extended_email_and_ipv6_forms_are_masked(generic, text, expected):
    assert generic.clean(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "http:",
        "https:",
        "ftp:",
        "mailto:",
        "javascript:",
        "data:",
        "vbscript:",
        "www.",
        "www..com",
    ],
)
def test_incomplete_schemes_and_empty_www_are_preserved(generic, text):
    assert generic.clean(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("https://example.com/a(b", LINK_TOKEN),
        ("https://example.com/a(b(c))", LINK_TOKEN),
        ("https://example.com/a_(b)).", f"{LINK_TOKEN})."),
        ("(http://example.com)next", f"({LINK_TOKEN})next"),
    ],
)
def test_url_path_parentheses_and_brackets_are_consistent(generic, text, expected):
    assert generic.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("discord.gg/abc_(def)", LINK_TOKEN),
        ("discord.gg/a(b", LINK_TOKEN),
        ("discord.gg/", LINK_TOKEN),
        ("@discord.gg", "@discord.gg"),
    ],
)
def test_discord_invite_parentheses_and_at_prefix(discord, text, expected):
    assert discord.clean(text) == expected


@pytest.mark.parametrize("text", ["1.2.3.4.5", "999.999.999.999"])
def test_partial_or_invalid_ipv4_is_not_masked(generic, text):
    assert generic.clean(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(http://example.com)next", "([LINK])next"),
        ("see(https://example.com)next", "see([LINK])next"),
        ("http://example.com)[x]", "[LINK])[x]"),
        ("[a [https://in.com]](https://out.com)", "[a [[LINK]]]([LINK])"),
        ("javascript: alert(1)", LINK_TOKEN),
        ("javascript:\nalert(1)", LINK_TOKEN),
    ],
)
def test_url_masking_preserves_unbalanced_brackets_and_following_text(generic, text, expected):
    assert generic.clean(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "std::vector::size",
        "std::vector: push",
        "::std::vector",
        "foo::bar:",
        "items[index](value)",
        "results[0](x)",
        "obj.name = 'x'",
        "user.email",
        "config.dev",
        "data.info",
        "the .com era",
        "go .com now",
    ],
)
def test_code_and_prose_false_positives_are_preserved(generic, text):
    assert generic.clean(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\u25fb\ufe0f", "\u25fb\ufe0f"),
        ("\u2934\ufe0f", "\u2934\ufe0f"),
        ("\u00b0\u200d\u00b0", "\u00b0\u00b0"),
        ("\u2190\u200d\u2192", "\u2190\u2192"),
        ("\U0001f3f4\U000e0067", "\U0001f3f4"),
        ("\U0001f3f4\U000e007f", "\U0001f3f4"),
        ("\U0001f3f4\u200b\U000e0067\U000e007f", "\U0001f3f4"),
        ("1\ufe0f\u200b\u20e3", "1\ufe0f\u20e3"),
        ("1\ufe0f\u0301\u20e3", "1\ufe0f\u20e3"),
        ("x.a\U0001f1fa\u0301", "x.a\U0001f1fa"),
    ],
)
def test_emoji_boundaries_and_malformed_tag_sequences_are_sanitized(generic, text, expected):
    output = generic.clean(text)
    assert output == expected
    assert generic.clean(output) == output


def test_malformed_emoji_tag_sequence_does_not_leak_format_characters(generic):
    output = generic.clean("\U0001f3f4\U000e0067")
    assert "\U000e0067" not in output


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x" * 3994 + ":blob.zzz:" + "yyyyy", "x" * 3994),
        ("x" * 3993 + ":blob:cat:" + "yyyyy", "x" * 3993),
        ("x" * 3989 + "foo@example.com" + "yyyyy", "x" * 3989 + "foo"),
        ("x" * 3988 + " jos\u00e9@ex\u00e4mple.com" + "yyyyy", "x" * 3988 + " jose"),
        ("x" * 3992 + "foo@[127.0.0.1]" + "yyyyy", "x" * 3992 + "foo"),
        ("x" * 3998 + "a**bold**" + "yyyyy", "x" * 3998 + "a"),
        ("x" * 3996 + "foo__bar" + "yyyyy", "x" * 3996 + "foo"),
        ("x" * 3998 + "https://example.com", "x" * 3998),
        ("x" * 3998 + "www.example.com", "x" * 3998),
        ("x" * 3999 + "//example.com", "x" * 3999 + "/"),
        ("x" * 3990 + "javascript:alert(1)", "x" * 3990),
    ],
)
def test_input_cap_backoff_covers_shortcodes_emails_delimiters_and_schemes(text, expected):
    cleaner = TextCleaner()
    output = cleaner.clean(text)
    assert output == expected
    assert cleaner.clean(output) == output


def test_input_cap_does_not_leave_partial_generic_scheme():
    cleaner = TextCleaner()
    output = cleaner.clean("x" * 3995 + "ws://example.com")
    assert len(output) <= MAX_TEXT_LENGTH
    assert "ws://" not in output
    assert cleaner.clean(output) == output


def test_output_cap_keeps_custom_tokens_containing_delimiters_intact():
    token = "**X**"
    cleaner = TextCleaner(ruleset=RuleSet({token: "x"}), mask_ruleset=True)
    output = cleaner.clean("x" * 900)
    assert len(output) == MAX_TEXT_LENGTH
    assert output.endswith(token)
    assert cleaner.clean(output) == output


def test_only_discord_cleaner_masks_bare_discord_invites(auto, discord, generic, reddit, twitter):
    text = "join discord.gg/abc123 now"
    assert generic.clean(text) == text
    assert reddit.clean(text) == text
    assert twitter.clean(text) == text
    assert discord.clean(text) == f"join {LINK_TOKEN} now"
    assert auto.clean(text) == f"join {LINK_TOKEN} now"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("discord.gg/abc123", LINK_TOKEN),
        ("DISCORD.GG/AbC", LINK_TOKEN),
        ("discord.gg", LINK_TOKEN),
        ("discord.gg/abc123.", f"{LINK_TOKEN}."),
        ("discord.gg/abc123 extra", f"{LINK_TOKEN} extra"),
        ("mydiscord.gg/abc", "mydiscord.gg/abc"),
        ("//discord.gg/abc", "//discord.gg/abc"),
        ("discord.com/invite/abc123", "discord.com/invite/abc123"),
        ("discordapp.com/invite/abc123", "discordapp.com/invite/abc123"),
        ("dsc.gg/abc", "dsc.gg/abc"),
        ("discord.me/abc", "discord.me/abc"),
    ],
)
def test_discord_invite_rule_is_limited_to_discord_gg(discord, text, expected):
    assert discord.clean(text) == expected


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("[\uff38\uff39\uff3a]", "[XYZ]"),
        ("[\u00e9]", "[e]"),
    ],
)
def test_custom_tokens_are_normalized_and_idempotent(token, expected):
    cleaner = TextCleaner(ruleset=RuleSet({token: "x"}), mask_ruleset=True)
    once = cleaner.clean("x")
    assert once == expected
    assert cleaner.clean(once) == once


# ---------------------------------------------------------------------------
# Adversarial hardening: backtracking, candidate parity, caps, edge syntax
# ---------------------------------------------------------------------------


def test_repeated_shortcode_names_do_not_backtrack_exponentially(generic):
    text = ":" + "aa:" * 24 + "x"
    assert generic.clean(text) == f"{EMOJI_TOKEN}" * 24 + "x"
    larger = ":" + "aa:" * 100 + "x"
    assert generic.clean(larger) == f"{EMOJI_TOKEN}" * 100 + "x"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (":blobcat:hello", f"{EMOJI_TOKEN}hello"),
        (":blobcat:123", f"{EMOJI_TOKEN}123"),
        ("a::www.example.com:", f"a::{LINK_TOKEN}:"),
        ("std::www.example.com:", "std::[LINK]:"),
        ("a::vbscript:msgbox:", f"a::{LINK_TOKEN}:"),
        ("a::javascript:alert:", f"a::{LINK_TOKEN}:"),
        ("a::data:text:", f"a::{LINK_TOKEN}:"),
        (":www.example.com:", f":{LINK_TOKEN}:"),
        (":vbscript:msgbox:", f":{LINK_TOKEN}:"),
    ],
)
def test_shortcode_rules_do_not_shield_urls_or_schemes(generic, text, expected):
    assert generic.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\U0001f157ttp:example.com", LINK_TOKEN),
        ("h\u00d7xps:example.com", LINK_TOKEN),
        ("\u09f4://example.com", LINK_TOKEN),
    ],
)
def test_candidate_scan_handles_non_alpha_scheme_starts(generic, text, expected):
    assert generic.clean(text) == expected
    padded = "a" * 256 + " " + text
    assert generic.clean(padded) == "a" * 256 + " " + expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (":smile:discord.gg/abc", f":smile:{LINK_TOKEN}"),
        (":nope:discord.gg", f"{EMOJI_TOKEN}{LINK_TOKEN}"),
        ("@here:discord.gg/abc", f"@mass:{LINK_TOKEN}"),
        ("<foo:discord.gg/abc>", f"<foo:{LINK_TOKEN}>"),
        ("</x:discord.gg/abc>", f"</x:{LINK_TOKEN}>"),
        ("discord.gg:8080", LINK_TOKEN),
        ("discord.gg?x=1", LINK_TOKEN),
        ("discord.gg#frag", LINK_TOKEN),
        ("discord.gg/abc_(def)", LINK_TOKEN),
        ("discord.gg/a((((((((b))))))))", LINK_TOKEN),
        ("discord.gg/", LINK_TOKEN),
        ("discord.gg.evil.com", "discord.gg.evil.com"),
        ("discord.gg-evil.com", "discord.gg-evil.com"),
        ("evil.discord.gg", "evil.discord.gg"),
        ("d\u0131scord.gg/abc", LINK_TOKEN),
        ("@discord.gg", "@discord.gg"),
        ("\u2215discord.gg", "\u2215discord.gg"),
    ],
)
def test_discord_invite_boundaries_and_contexts(discord, text, expected):
    assert discord.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("foo@localhost.com", LINK_TOKEN),
        ("foo@localhost.co.uk", LINK_TOKEN),
        ("foo@127.0.0.1.com", LINK_TOKEN),
        ("foo@[::1].com", LINK_TOKEN),
        ("foo@localhost.com@evil.com", LINK_TOKEN),
        ("@foo.com@bar.com", "@foo.com@bar.com"),
    ],
)
def test_email_special_domains_and_multi_at_chains(generic, text, expected):
    assert generic.clean(text) == expected


def test_markdown_nested_parentheses(discord):
    assert TextCleaner().clean("[x](https://example.com/a(b(c)))") == f"[x]({LINK_TOKEN})"
    assert TextCleaner().clean("[x](foo(bar(baz)))") == f"[x]({LINK_TOKEN})"
    assert discord.clean("[x](https://example.com/a(b(c))) next") == f"[x]({LINK_TOKEN}) next"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("javascript:>alert(1)", LINK_TOKEN),
        ("javascript:</script><script>alert(1)", LINK_TOKEN),
        ("javascript:)alert(1)", LINK_TOKEN),
        ("data:>x", LINK_TOKEN),
        ("mailto:<x>", LINK_TOKEN),
        ("javascript:[x", LINK_TOKEN),
        ("data:,", f"{LINK_TOKEN},"),
        ("javascript:;", f"{LINK_TOKEN};"),
    ],
)
def test_colon_scheme_payload_edge_forms(generic, text, expected):
    assert generic.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("https://example.com\u203a", f"{LINK_TOKEN}\u203a"),
        ("\u2039https://example.com\u203a", f"\u2039{LINK_TOKEN}\u203a"),
        ("https://example.com\u2013", f"{LINK_TOKEN}\u2013"),
        ("https://example.com\u061f", f"{LINK_TOKEN}\u061f"),
        ("https://example.com\u0964", f"{LINK_TOKEN}\u0964"),
    ],
)
def test_extended_trailing_url_punctuation_is_preserved(generic, text, expected):
    assert generic.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("foo@example.comhttps://x.com", f"{LINK_TOKEN}{LINK_TOKEN}"),
        ("foo@example.commailto:x", f"{LINK_TOKEN}{LINK_TOKEN}"),
        ("a@b.chttps://x.com", f"{LINK_TOKEN}{LINK_TOKEN}"),
    ],
)
def test_email_fused_to_scheme_splits_into_two_tokens(generic, text, expected):
    assert generic.clean(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "http://",
        "https://",
        "mailto://",
        "ws://",
        "file://",
        "http:",
        "mailto:",
        "www.",
        "www..com",
        "www.1",
        "www.123",
    ],
)
def test_incomplete_scheme_and_invalid_www_forms_are_preserved(generic, text):
    assert generic.clean(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("https://x/a((((((((b))))))))", LINK_TOKEN),
        ("https://x/a(((((((((((((((b)))))))))))))))", LINK_TOKEN),
    ],
)
def test_deep_balanced_parentheses_in_urls(generic, text, expected):
    assert generic.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x" * 3998 + "\u3008#123\u3009", "x" * 3998),
        ("x" * 3999 + "\uff20everyone", "x" * 3999),
        ("x" * 3999 + "\uff1ablobcat\uff1a", "x" * 3999),
        ("x" * 3990 + '"foo bar"@example.com', "x" * 3990 + '"foo bar"'),
        ("x" * 3985 + "foo@example (.) com", "x" * 3985 + "foo"),
        ("x" * 3988 + "foo@example\u00b7com", "x" * 3988 + "foo"),
        ("x" * 3992 + "discord.gg/abc", "x" * 3992),
    ],
)
def test_input_cap_backoffs_for_lookalike_markup_emails_and_invites(discord, text, expected):
    assert discord.clean(text) == expected


def test_combining_mark_sanitization_stays_fast_enough(generic):
    # Regression guard for the quadratic next-visible scan; this should finish
    # almost instantly, not take ~1s or more.
    assert generic.clean("\u0301" * 4000) == ""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<@123>text", "@pingtext"),
        ("<@&123>abc", "@pingabc"),
        ("<@!123>123", "@ping123"),
        ("<@123>\u00e9", "@pinge"),
        ("<@123>\u4e2d", "@ping\u4e2d"),
        ("<@123>_x", "@ping_x"),
        ("discord.gg/a<@123>text", f"{LINK_TOKEN}@pingtext"),
    ],
)
def test_auto_cleaner_preserves_text_adjacent_to_mention_tokens(auto, text, expected):
    assert auto.clean(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("nigger(hello)", "[slur](hello)"),
        ("nigger(foo bar)", "[slur](foo bar)"),
        ("faggot(abc)", "[slur](abc)"),
        ("nigger(https://x.com)", "[slur]([LINK])"),
    ],
)
def test_slur_token_does_not_create_markdown_link(text, expected):
    cleaner = TextCleaner(mask_slurs=True)
    assert cleaner.clean(text) == expected
    assert cleaner.clean(expected) == expected


def test_tiered_slur_token_does_not_create_markdown_link():
    cleaner = TextCleaner(ruleset=SLUR_TIER_RULESET, mask_ruleset=True)
    assert cleaner.clean("nigger(hello)") == "[slur:severe](hello)"
    assert cleaner.clean("[slur:severe](hello)") == "[slur:severe](hello)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x(y)", "[X](y)"),
        ("bad(hello)", "[BAD](hello)"),
        ("x(foo bar)", "[X](foo bar)"),
    ],
)
def test_custom_bracket_token_does_not_create_markdown_link(text, expected):
    cleaner = TextCleaner(ruleset=RuleSet({"[X]": "x", "[BAD]": "bad"}), mask_ruleset=True)
    assert cleaner.clean(text) == expected
    assert cleaner.clean(expected) == expected


@pytest.mark.parametrize(
    "text",
    [
        "<mailto:>",
        "<javascript:>",
        "<data:>",
        "<vbscript:>",
        "<http:>",
        "<https:>",
        "<ftp:>",
        "<hxxp:>",
        "mailto:>",
    ],
)
def test_angle_wrapped_incomplete_colon_schemes_are_preserved(generic, text):
    assert generic.clean(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "foo@[IPv6:fe80::1%25eth0]",
        "foo@[fe80::1%eth0]",
        "foo@[IPv6:2001:db8::1]",
    ],
)
def test_email_bracket_ipv6_zone_ids_are_masked(generic, text):
    assert generic.clean(text) == LINK_TOKEN


@pytest.mark.parametrize("depth", [20, 64, 200])
def test_deep_balanced_parentheses_in_urls_and_markdown(generic, depth):
    url = "https://x/a" + "(" * depth + "b" + ")" * depth
    assert generic.clean(url) == LINK_TOKEN
    markdown = "[x](foo" + "(" * depth + "b" + ")" * depth + ")"
    assert generic.clean(markdown) == f"[x]({LINK_TOKEN})"


def test_input_cap_backs_off_partial_handles_and_reddit_refs(discord, twitter, reddit):
    assert discord.clean("x" * 3998 + " @everyone") == "x" * 3998
    assert discord.clean("x" * 3997 + " @everyone") == "x" * 3997
    assert discord.clean("x" * 3999 + " @here") == "x" * 3999
    assert twitter.clean("x" * 3998 + " @user") == "x" * 3998
    assert reddit.clean("x" * 3998 + " u/foobar") == "x" * 3998
    assert reddit.clean("x" * 3998 + " /u/foobar") == "x" * 3998
    assert reddit.clean("x" * 3996 + " /u/foobar") == "x" * 3996
    assert reddit.clean("x" * 3998 + " r/python") == "x" * 3998
