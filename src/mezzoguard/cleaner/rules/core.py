"""Shared rule and ruleset primitives."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

Replacement = str | Callable[[re.Match[str]], str]


@dataclass(frozen=True)
class Rule:
    """One named alternative in the global masking alternation."""

    name: str
    pattern: str
    replacement: Replacement  # literal (group-expanded) or callable


class RuleSet:
    """Token-keyed regex rules used by ``TextCleaner.violates()`` and ``clean()``.

    Mapping keys are replacement tokens returned by the cleaner when masking is
    enabled; values are regex patterns (or iterables of patterns) that map to
    that token. Patterns are compiled once at construction. String patterns are
    case-insensitive by default, matching the cleaner's masking rules; pass
    ``ignore_case=False`` to keep them case-sensitive. Precompiled ``re.Pattern``
    objects are used as-is.
    """

    def __init__(
        self,
        rules: Mapping[str, str | re.Pattern[str] | Iterable[str | re.Pattern[str]]] | Iterable[Rule] = (),
        *,
        ignore_case: bool = True,
    ) -> None:
        items = rules.items() if isinstance(rules, Mapping) else ((rule.name, rule.pattern) for rule in rules)
        flags = re.IGNORECASE | re.UNICODE if ignore_case else re.UNICODE
        compiled: dict[str, tuple[re.Pattern[str], ...]] = {}
        for token, patterns in items:
            if not isinstance(token, str) or not token:
                raise ValueError("rule tokens must be non-empty strings")
            if isinstance(patterns, (str, re.Pattern)):
                values: Iterable[str | re.Pattern[str]] = (patterns,)
            else:
                try:
                    values = tuple(patterns)
                except TypeError as exc:
                    raise TypeError("rule patterns must be strings, compiled regex patterns, or iterables") from exc
            compiled_patterns: list[re.Pattern[str]] = []
            for pattern in values:
                if isinstance(pattern, re.Pattern):
                    compiled_patterns.append(pattern)
                elif isinstance(pattern, str):
                    compiled_patterns.append(re.compile(pattern, flags))
                else:
                    raise TypeError("rule patterns must be strings or compiled regex patterns")
            compiled[token] = tuple(compiled_patterns)
        self._rules: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = tuple(compiled.items())
        self._names: tuple[str, ...] = tuple(compiled)

    @property
    def names(self) -> tuple[str, ...]:
        """Replacement tokens / rule names in insertion order."""
        return self._names

    @property
    def tokens(self) -> tuple[str, ...]:
        """Alias for :attr:`names`; mapping keys are replacement tokens."""
        return self._names

    @property
    def rules(self) -> tuple[tuple[str, tuple[re.Pattern[str], ...]], ...]:
        """Compiled ``(token, patterns)`` pairs in insertion order."""
        return self._rules

    def __len__(self) -> int:
        return len(self._rules)

    def __bool__(self) -> bool:
        return bool(self._rules)

    def matches(self, text: str) -> bool:
        """Return whether any pattern matches ``text``."""
        return any(pattern.search(text) is not None for _, patterns in self._rules for pattern in patterns)

    def matching_names(self, text: str) -> set[str]:
        """Return the tokens/names with at least one pattern matching ``text``."""
        return {
            token for token, patterns in self._rules if any(pattern.search(text) is not None for pattern in patterns)
        }

    def matching_tokens(self, text: str) -> set[str]:
        """Alias for :meth:`matching_names`; returns matching replacement tokens."""
        return self.matching_names(text)


__all__ = ["Replacement", "Rule", "RuleSet"]
