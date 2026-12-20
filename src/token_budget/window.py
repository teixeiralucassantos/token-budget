"""Fitting a conversation into a context window."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .counting import TokenCounter, get_counter
from .messages import (
    TOKENS_PER_MESSAGE,
    TOKENS_PER_REPLY,
    Message,
    Priority,
    Role,
    count_message,
    count_messages,
)


class BudgetExceededError(RuntimeError):
    """Raised when even the undroppable messages do not fit."""

    def __init__(self, required: int, available: int) -> None:
        super().__init__(
            f"required messages need {required} tokens but only {available} are available"
        )
        self.required = required
        self.available = available


@dataclass(frozen=True)
class Budget:
    """How the context window is divided.

    ``reserved_for_output`` is the part of the window the reply will occupy.
    Forgetting it is the classic bug: the prompt fits, the response has nowhere
    to go, and the request fails after you have already paid for the tokens.
    """

    context_window: int
    reserved_for_output: int = 1024
    reserved_for_overhead: int = 0

    def __post_init__(self) -> None:
        if self.context_window < 1:
            raise ValueError("context_window must be positive")
        if self.reserved_for_output < 0 or self.reserved_for_overhead < 0:
            raise ValueError("reservations must not be negative")
        if self.available <= 0:
            raise ValueError(
                f"nothing left for input: a {self.context_window}-token window "
                f"minus {self.reserved_for_output + self.reserved_for_overhead} reserved"
            )

    @property
    def available(self) -> int:
        """Tokens the input may use."""
        return self.context_window - self.reserved_for_output - self.reserved_for_overhead

    def remaining(self, used: int) -> int:
        return self.available - used

    def utilisation(self, used: int) -> float:
        return used / self.available if self.available else 0.0


@dataclass
class FitResult:
    """What fitting produced, and what it cost."""

    messages: list[Message]
    tokens: int
    dropped: list[Message] = field(default_factory=list)
    truncated: list[Message] = field(default_factory=list)
    summary: str | None = None

    @property
    def lost_messages(self) -> int:
        return len(self.dropped)

    @property
    def changed(self) -> bool:
        return bool(self.dropped or self.truncated or self.summary)

    def report(self) -> str:
        parts = [f"{len(self.messages)} message(s), {self.tokens} token(s)"]
        if self.dropped:
            parts.append(f"{len(self.dropped)} dropped")
        if self.truncated:
            parts.append(f"{len(self.truncated)} truncated")
        if self.summary:
            parts.append("summarised")
        return ", ".join(parts)


def truncate_text(
    text: str, counter: TokenCounter, limit: int, *, from_end: bool = False
) -> str:
    """Cut ``text`` down to ``limit`` tokens by binary search on length.

    Searching rather than estimating means the result honours the limit for
    *any* counter, including an exact tokenizer whose behaviour no character
    ratio predicts.
    """
    if limit <= 0:
        return ""
    if counter.count(text) <= limit:
        return text

    low, high = 0, len(text)
    best = ""
    while low <= high:
        middle = (low + high) // 2
        candidate = text[-middle:] if from_end else text[:middle]
        if counter.count(candidate) <= limit:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


class ContextWindow:
    """Fits a conversation into a budget, by priority.

    >>> window = ContextWindow(Budget(context_window=100, reserved_for_output=10))
    >>> window.budget.available
    90
    """

    def __init__(
        self,
        budget: Budget,
        counter: TokenCounter | None = None,
        *,
        per_message: int = TOKENS_PER_MESSAGE,
        per_reply: int = TOKENS_PER_REPLY,
    ) -> None:
        self.budget = budget
        self.counter = counter or get_counter("heuristic")
        self.per_message = per_message
        self.per_reply = per_reply

    def count(self, messages: Sequence[Message]) -> int:
        return count_messages(
            messages, self.counter, per_message=self.per_message, per_reply=self.per_reply
        )

    def fits(self, messages: Sequence[Message]) -> bool:
        return self.count(messages) <= self.budget.available

    def _required(self, messages: Sequence[Message]) -> list[Message]:
        return [m for m in messages if not m.is_droppable]

    def fit(
        self,
        messages: Sequence[Message],
        *,
        allow_truncation: bool = True,
        summarizer: Callable[[Sequence[Message]], str] | None = None,
    ) -> FitResult:
        """Drop and truncate until the conversation fits.

        Order of operations, cheapest loss first:

        1. If it already fits, change nothing.
        2. Drop droppable messages, lowest priority first and oldest first
           within a priority.
        3. If still too large, truncate the longest droppable message.
        4. If the undroppable messages alone exceed the budget, raise.
        """
        messages = list(messages)
        if self.fits(messages):
            return FitResult(messages=messages, tokens=self.count(messages))

        required = self._required(messages)
        required_tokens = self.count(required)
        if required_tokens > self.budget.available:
            raise BudgetExceededError(required_tokens, self.budget.available)

        # Drop in the order we are least sorry to lose: lowest priority first,
        # and within one priority the oldest, since recency usually helps.
        # Indices, not messages: two turns with identical text are equal by
        # value, and dropping "the message" would remove both.
        order = sorted(
            (index for index, m in enumerate(messages) if m.is_droppable),
            key=lambda index: (-messages[index].priority.value, index),
        )

        removed: set[int] = set()
        shortened: dict[int, Message] = {}
        kept = list(messages)

        def assemble() -> list[Message]:
            return [
                shortened.get(i, m)
                for i, m in enumerate(messages)
                if i not in removed
            ]

        for index in order:
            if self.fits(kept):
                break
            # Prefer losing part of a message to losing all of it: if cutting
            # this one down is enough, cut it and stop.
            if allow_truncation:
                probe = dict(shortened)
                probe[index] = messages[index].replace_content("")
                candidate = [
                    probe.get(i, m) for i, m in enumerate(messages) if i not in removed
                ]
                if self.fits(candidate):
                    break
            removed.add(index)
            kept = assemble()

        dropped = [messages[i] for i in sorted(removed)]

        summary = None
        if dropped and summarizer is not None:
            first_pass_dropped = list(dropped)
            summary = summarizer(dropped)
            note = Message(
                role=Role.SYSTEM,
                content=summary,
                priority=Priority.HIGH,
                metadata={"generated": "summary"},
            )
            # A summary of several turns is worth more than one more raw turn,
            # so drop further to make room for it rather than discarding it.
            for index in [None, *order]:
                if index is not None:
                    if index in removed:
                        continue
                    removed.add(index)
                    kept = assemble()
                if self.fits([note] + kept):
                    dropped = [messages[i] for i in sorted(removed)]
                    # Dropping further to make room changed what the summary
                    # describes, so regenerate it once against the final set.
                    if len(dropped) != len(first_pass_dropped):
                        regenerated = summarizer(dropped)
                        retry_note = note.replace_content(regenerated)
                        if self.fits([retry_note] + kept):
                            note, summary = retry_note, regenerated
                    kept = [note] + kept
                    break
            else:
                summary = None

        truncated: list[Message] = []
        if not self.fits(kept) and allow_truncation:
            kept, truncated = self._truncate_to_fit(kept)

        if not self.fits(kept):
            raise BudgetExceededError(self.count(kept), self.budget.available)

        return FitResult(
            messages=kept,
            tokens=self.count(kept),
            dropped=dropped,
            truncated=truncated,
            summary=summary,
        )

    def _truncate_to_fit(
        self, messages: Sequence[Message]
    ) -> tuple[list[Message], list[Message]]:
        """Shrink the longest droppable message until the set fits."""
        kept = list(messages)
        truncated: list[Message] = []

        for _ in range(len(kept)):
            if self.fits(kept):
                break
            candidates = [
                index for index, m in enumerate(kept) if m.is_droppable and m.content
            ]
            if not candidates:
                break

            longest = max(
                candidates, key=lambda index: count_message(kept[index], self.counter)
            )
            excess = self.count(kept) - self.budget.available
            current = self.counter.count(kept[longest].content)
            target = max(0, current - excess)

            shortened = truncate_text(kept[longest].content, self.counter, target)
            original = kept[longest]
            kept[longest] = original.replace_content(shortened)
            truncated.append(original)

        return kept, truncated

    def sliding_window(
        self, messages: Sequence[Message], *, keep_last: int = 0
    ) -> list[Message]:
        """Keep required messages, the last ``keep_last`` turns, then as much
        recent history as fits.

        A simpler policy than :meth:`fit` for plain chat, where recency really
        is the right proxy for relevance.
        """
        messages = list(messages)
        required = self._required(messages)
        tail = messages[len(messages) - keep_last :] if keep_last else []

        selected = {id(m) for m in required} | {id(m) for m in tail}
        base = [m for m in messages if id(m) in selected]
        if self.count(base) > self.budget.available:
            raise BudgetExceededError(self.count(base), self.budget.available)

        for message in reversed(messages):
            if id(message) in selected:
                continue
            candidate = [m for m in messages if id(m) in selected | {id(message)}]
            if self.count(candidate) > self.budget.available:
                break
            selected.add(id(message))

        return [m for m in messages if id(m) in selected]
