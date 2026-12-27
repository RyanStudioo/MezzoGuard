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
        "http:example.com",
        "https:example.com",
        "ftp:example.com",
        "hxxps://example.com",
        "hxxp://example.com",
        "example[.]com",
        "example(.)com",
        "//example.com/path",
    ],
)
def test_scheme_less_and_obfuscated_links_are_masked(text):
    assert TextCleaner().clean(text) == LINK_TOKEN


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
        ("example.com/u/name", LINK_TOKEN),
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
        ("a_www.example.com", LINK_TOKEN),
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
