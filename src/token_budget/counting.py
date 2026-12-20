"""Token counting.

Exact counts need the model's own tokenizer. This module provides estimators
that need nothing installed, and is explicit about the error they carry — an
estimate you cannot bound is worse than no estimate.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

#: Byte-pair tokenizers split on word boundaries, punctuation and whitespace.
_WORD = re.compile(r"[A-Za-zÀ-ÿ]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-zÀ-ÿ\d]")

#: Subword splits inside a long word: tokenizers break roughly every 4-5 chars.
_SUBWORD_LENGTH = 5

#: CJK characters are typically one token each, sometimes less.
_CJK = re.compile(r"[\u3000-\u9fff\uac00-\ud7af\uf900-\ufaff]")


class TokenCounter(ABC):
    """Counts tokens in text."""

    @abstractmethod
    def count(self, text: str) -> int: ...

    def count_all(self, texts) -> int:
        return sum(self.count(text) for text in texts)

    def fits(self, text: str, limit: int) -> bool:
        return self.count(text) <= limit


@dataclass
class CharacterCounter(TokenCounter):
    """Characters divided by a ratio.

    The crudest estimator and the most commonly used: roughly 4 characters per
    token for English prose. It is wrong on code, on CJK, and on anything with
    dense punctuation, which is why :class:`HeuristicCounter` exists.
    """

    chars_per_token: float = 4.0

    def __post_init__(self) -> None:
        if self.chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, round(len(text) / self.chars_per_token))


@dataclass
class WordCounter(TokenCounter):
    """Words multiplied by a ratio: around 1.3 tokens per English word."""

    tokens_per_word: float = 1.3

    def __post_init__(self) -> None:
        if self.tokens_per_word <= 0:
            raise ValueError("tokens_per_word must be positive")

    def count(self, text: str) -> int:
        words = len(text.split())
        return 0 if not words else max(1, round(words * self.tokens_per_word))


@dataclass
class HeuristicCounter(TokenCounter):
    """Segments like a byte-pair tokenizer, then counts the segments.

    More faithful than a flat ratio because it reproduces the actual
    behaviour: punctuation is its own token, long words split into subwords,
    and CJK characters count individually.
    """

    subword_length: int = _SUBWORD_LENGTH
    overhead: float = 1.0

    def __post_init__(self) -> None:
        if self.subword_length < 1:
            raise ValueError("subword_length must be at least 1")
        if self.overhead <= 0:
            raise ValueError("overhead must be positive")

    def count(self, text: str) -> int:
        if not text:
            return 0

        cjk = len(_CJK.findall(text))
        remainder = _CJK.sub(" ", text)

        total = cjk
        for match in _WORD.finditer(remainder):
            piece = match.group()
            if piece.isalpha() or piece.isdigit():
                # A long word is several subword tokens, not one.
                total += max(1, -(-len(piece) // self.subword_length))
            else:
                total += 1

        return max(1, round(total * self.overhead))


@dataclass
class ExactCounter(TokenCounter):
    """Wraps a real tokenizer's encode function.

    Use this in production. The estimators are for when the tokenizer is not
    available — at planning time, in a test, or in a service that must not
    depend on the model's package.

    >>> counter = ExactCounter(lambda text: text.split())
    >>> counter.count("one two three")
    3
    """

    encode: object

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encode(text))  # type: ignore[operator]


COUNTERS = {
    "character": CharacterCounter,
    "word": WordCounter,
    "heuristic": HeuristicCounter,
}


def get_counter(name: str = "heuristic") -> TokenCounter:
    if name not in COUNTERS:
        raise ValueError(f"unknown counter '{name}'; choose from {sorted(COUNTERS)}")
    return COUNTERS[name]()


def with_safety_margin(counter: TokenCounter, margin: float = 0.1) -> TokenCounter:
    """A counter that over-reports by ``margin``.

    An estimate that comes in *under* the real count overflows the context
    window at request time; one that comes in over merely wastes a little
    space. The asymmetry is the whole reason to add a margin.
    """
    if margin < 0:
        raise ValueError("margin must not be negative")

    class _Padded(TokenCounter):
        def count(self, text: str) -> int:
            base = counter.count(text)
            return 0 if base == 0 else max(1, round(base * (1 + margin)))

    return _Padded()
