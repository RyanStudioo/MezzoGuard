"""Markdown link/image masking rules."""

from __future__ import annotations

# Markdown inline links/images are matched as a whole so that a prose "](...)"
# cannot be mistaken for a link. The callable re-emits the link text after
# masking it with the non-Markdown rules, so mentions inside the text are still
# masked, and replaces the destination/title with the link token.
_MD_PAREN_PAIR = r"\([^()\s]*\)"
for _md_paren_depth in range(256):
    _MD_PAREN_PAIR = rf"\([^()\s]*(?:{_MD_PAREN_PAIR}[^()\s]*)*\)"
del _md_paren_depth

MARKDOWN_LINK_PATTERN = (
    # The [LINK] guard sits inside md_prefix so it is only evaluated at a
    # "[" (or "![") position instead of at every character. A word character
    # immediately before the bracket is code indexing/calling syntax
    # (``items[index](value)``), not a Markdown link.
    r"(?<![^\W_])(?P<md_prefix>!?\[(?!(?i:LINK)\]\())"
    r"(?P<md_text>[^\[\]\n]*)"
    r"\]\("
    # Prefer a properly balanced destination, then fall back to "anything up to
    # the next paren" so a malformed destination is still consumed on this pass.
    rf"(?:<[^<>\n]*>|[^()\s]+(?:{_MD_PAREN_PAIR}[^()\s]*)*|[^)\s]+)"
    r"(?:\s+(?:\"[^\"\n]*\"|'[^'\n]*'))?"
    r"\s*\)"
)

__all__ = ["MARKDOWN_LINK_PATTERN"]
