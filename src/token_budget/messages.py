"""Conversation messages and the per-message overhead a window must pay for."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from .counting import TokenCounter


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Priority(int, Enum):
    """What survives when the window is too small.

    Priority, not recency, is what should decide: a system prompt from the
    start of the conversation usually matters more than the last pleasantry.
    """

    CRITICAL = 0   # never dropped; a window too small to hold these is an error
    HIGH = 1
    NORMAL = 2
    LOW = 3        # dropped first


@dataclass
class Message:
    """One turn, with the priority that decides whether it survives truncation."""

    role: Role
    content: str
    priority: Priority = Priority.NORMAL
    #: Set for a message that must stay whichever priority it carries.
    pinned: bool = False
    name: str | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.role, str):
            self.role = Role(self.role)
        if isinstance(self.priority, int) and not isinstance(self.priority, Priority):
            self.priority = Priority(self.priority)
        # A system message is load-bearing by default: dropping it changes the
        # model's behaviour far more than dropping a turn of chat.
        if self.role is Role.SYSTEM and self.priority is Priority.NORMAL:
            self.priority = Priority.CRITICAL

    @property
    def is_droppable(self) -> bool:
        return not self.pinned and self.priority is not Priority.CRITICAL

    def to_dict(self) -> dict:
        payload = {"role": self.role.value, "content": self.content}
        if self.name:
            payload["name"] = self.name
        return payload

    def replace_content(self, content: str) -> "Message":
        return Message(
            role=self.role,
            content=content,
            priority=self.priority,
            pinned=self.pinned,
            name=self.name,
            metadata=dict(self.metadata),
        )


#: Tokens a chat API spends per message on role markers and separators, on top
#: of the content itself. Ignoring it is the usual cause of an overflow that
#: "should have fit".
TOKENS_PER_MESSAGE = 4
#: Tokens spent priming the reply.
TOKENS_PER_REPLY = 3


def count_message(
    message: Message, counter: TokenCounter, *, per_message: int = TOKENS_PER_MESSAGE
) -> int:
    """Tokens for one message, including its structural overhead."""
    total = counter.count(message.content) + per_message
    if message.name:
        total += counter.count(message.name)
    return total


def count_messages(
    messages: Sequence[Message],
    counter: TokenCounter,
    *,
    per_message: int = TOKENS_PER_MESSAGE,
    per_reply: int = TOKENS_PER_REPLY,
) -> int:
    """Tokens for a whole conversation, overhead included.

    >>> from token_budget import HeuristicCounter
    >>> count_messages([], HeuristicCounter())
    3
    """
    total = sum(count_message(m, counter, per_message=per_message) for m in messages)
    return total + per_reply
