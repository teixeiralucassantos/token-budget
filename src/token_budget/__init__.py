"""token-budget: count tokens and fit conversations into a context window."""

from .counting import (
    COUNTERS,
    CharacterCounter,
    ExactCounter,
    HeuristicCounter,
    TokenCounter,
    WordCounter,
    get_counter,
    with_safety_margin,
)
from .messages import (
    TOKENS_PER_MESSAGE,
    TOKENS_PER_REPLY,
    Message,
    Priority,
    Role,
    count_message,
    count_messages,
)
from .window import Budget, BudgetExceededError, ContextWindow, FitResult, truncate_text

__version__ = "0.1.0"

__all__ = [
    "COUNTERS",
    "TOKENS_PER_MESSAGE",
    "TOKENS_PER_REPLY",
    "Budget",
    "BudgetExceededError",
    "CharacterCounter",
    "ContextWindow",
    "ExactCounter",
    "FitResult",
    "HeuristicCounter",
    "Message",
    "Priority",
    "Role",
    "TokenCounter",
    "WordCounter",
    "count_message",
    "count_messages",
    "get_counter",
    "truncate_text",
    "with_safety_margin",
]
