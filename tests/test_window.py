import pytest

from token_budget import (
    Budget,
    BudgetExceededError,
    CharacterCounter,
    ContextWindow,
    HeuristicCounter,
    Message,
    Priority,
    Role,
    count_message,
    count_messages,
    truncate_text,
)


def chat(role, text, **kwargs):
    return Message(role=role, content=text, **kwargs)


class TestMessage:
    def test_role_accepts_a_string(self):
        assert chat("user", "hi").role is Role.USER

    def test_system_messages_default_to_critical(self):
        """Dropping a system prompt changes behaviour far more than a turn of chat."""
        assert chat(Role.SYSTEM, "You are helpful").priority is Priority.CRITICAL

    def test_explicit_priority_on_a_system_message_is_respected(self):
        message = chat(Role.SYSTEM, "note", priority=Priority.LOW)
        assert message.priority is Priority.LOW

    def test_critical_messages_are_not_droppable(self):
        assert not chat(Role.SYSTEM, "prompt").is_droppable

    def test_pinned_messages_are_not_droppable(self):
        assert not chat(Role.USER, "keep me", pinned=True).is_droppable

    def test_normal_messages_are_droppable(self):
        assert chat(Role.USER, "chatter").is_droppable

    def test_replace_content_preserves_the_rest(self):
        original = chat(Role.USER, "long", priority=Priority.HIGH, pinned=True)
        shortened = original.replace_content("sh")
        assert shortened.content == "sh"
        assert shortened.priority is Priority.HIGH and shortened.pinned

    def test_to_dict_is_api_shaped(self):
        assert chat(Role.USER, "hi").to_dict() == {"role": "user", "content": "hi"}

    def test_name_is_included_when_set(self):
        assert chat(Role.TOOL, "result", name="search").to_dict()["name"] == "search"


class TestCounting:
    def test_overhead_is_charged_per_message(self):
        counter = CharacterCounter()
        message = chat(Role.USER, "hello")
        assert count_message(message, counter) > counter.count("hello")

    def test_empty_conversation_still_pays_for_the_reply(self):
        """Ignoring structural overhead is the usual cause of a surprise overflow."""
        assert count_messages([], CharacterCounter()) == 3

    def test_total_exceeds_the_sum_of_contents(self):
        counter = CharacterCounter()
        messages = [chat(Role.USER, "a" * 40), chat(Role.ASSISTANT, "b" * 40)]
        assert count_messages(messages, counter) > 20

    def test_name_adds_tokens(self):
        counter = CharacterCounter()
        plain = count_message(chat(Role.TOOL, "x"), counter)
        named = count_message(chat(Role.TOOL, "x", name="a_long_tool_name"), counter)
        assert named > plain


class TestBudget:
    def test_available_subtracts_the_reservations(self):
        budget = Budget(context_window=1000, reserved_for_output=200, reserved_for_overhead=50)
        assert budget.available == 750

    def test_remaining_and_utilisation(self):
        budget = Budget(context_window=1000, reserved_for_output=0)
        assert budget.remaining(250) == 750
        assert budget.utilisation(250) == pytest.approx(0.25)

    def test_over_reservation_is_rejected_at_construction(self):
        """Better to fail here than to discover it at request time."""
        with pytest.raises(ValueError, match="nothing left for input"):
            Budget(context_window=100, reserved_for_output=100)

    def test_non_positive_window_rejected(self):
        with pytest.raises(ValueError, match="context_window"):
            Budget(context_window=0)

    def test_negative_reservation_rejected(self):
        with pytest.raises(ValueError, match="must not be negative"):
            Budget(context_window=100, reserved_for_output=-1)


class TestTruncateText:
    counter = HeuristicCounter()

    def test_short_text_is_unchanged(self):
        assert truncate_text("hello", self.counter, 100) == "hello"

    def test_result_honours_the_limit(self):
        text = "word " * 200
        cut = truncate_text(text, self.counter, 20)
        assert self.counter.count(cut) <= 20

    def test_keeps_the_beginning_by_default(self):
        assert truncate_text("abcdefghij " * 20, self.counter, 5).startswith("abc")

    def test_from_end_keeps_the_tail(self):
        text = "start " + "middle " * 50 + "finish"
        assert truncate_text(text, self.counter, 5, from_end=True).endswith("finish")

    def test_zero_limit_gives_nothing(self):
        assert truncate_text("anything", self.counter, 0) == ""

    def test_works_with_an_exact_tokenizer(self):
        """Binary search honours any counter, not just a character ratio."""
        from token_budget import ExactCounter

        counter = ExactCounter(lambda t: t.split())
        cut = truncate_text("one two three four five six", counter, 3)
        assert counter.count(cut) <= 3


class TestFit:
    @pytest.fixture
    def counter(self):
        return CharacterCounter(chars_per_token=4.0)

    def test_a_conversation_that_fits_is_untouched(self, counter):
        window = ContextWindow(Budget(context_window=1000, reserved_for_output=0), counter)
        messages = [chat(Role.USER, "hi"), chat(Role.ASSISTANT, "hello")]
        result = window.fit(messages)
        assert result.messages == messages and not result.changed

    def test_low_priority_is_dropped_first(self, counter):
        window = ContextWindow(Budget(context_window=60, reserved_for_output=0), counter)
        messages = [
            chat(Role.SYSTEM, "s" * 40),
            chat(Role.USER, "low" * 40, priority=Priority.LOW),
            chat(Role.USER, "high" * 10, priority=Priority.HIGH),
        ]
        result = window.fit(messages, allow_truncation=False)
        assert all(m.priority is not Priority.LOW for m in result.messages)

    def test_the_system_prompt_survives(self, counter):
        window = ContextWindow(Budget(context_window=60, reserved_for_output=0), counter)
        messages = [chat(Role.SYSTEM, "prompt")] + [
            chat(Role.USER, "x" * 100) for _ in range(5)
        ]
        result = window.fit(messages)
        assert result.messages[0].role is Role.SYSTEM

    def test_pinned_messages_survive(self, counter):
        window = ContextWindow(Budget(context_window=80, reserved_for_output=0), counter)
        messages = [
            chat(Role.USER, "x" * 200),
            chat(Role.USER, "pinned", pinned=True),
            chat(Role.USER, "y" * 200),
        ]
        result = window.fit(messages)
        assert any(m.content == "pinned" for m in result.messages)

    def test_result_fits_the_budget(self, counter):
        window = ContextWindow(Budget(context_window=100, reserved_for_output=0), counter)
        messages = [chat(Role.USER, "x" * 300) for _ in range(10)]
        result = window.fit(messages)
        assert result.tokens <= window.budget.available

    def test_oldest_goes_first_within_a_priority(self, counter):
        window = ContextWindow(Budget(context_window=40, reserved_for_output=0), counter)
        messages = [chat(Role.USER, f"turn {i} " + "x" * 50) for i in range(4)]
        result = window.fit(messages, allow_truncation=False)
        kept = " ".join(m.content for m in result.messages)
        assert "turn 3" in kept

    def test_identical_messages_are_dropped_one_at_a_time(self, counter):
        """Equal-by-value messages must not be removed as a group."""
        window = ContextWindow(Budget(context_window=60, reserved_for_output=0), counter)
        messages = [chat(Role.USER, "same text here") for _ in range(8)]
        result = window.fit(messages, allow_truncation=False)
        assert 0 < len(result.messages) < 8

    def test_truncation_shrinks_rather_than_drops(self, counter):
        window = ContextWindow(Budget(context_window=40, reserved_for_output=0), counter)
        messages = [chat(Role.SYSTEM, "s"), chat(Role.USER, "x" * 400)]
        result = window.fit(messages, allow_truncation=True)
        assert result.truncated
        assert result.tokens <= window.budget.available

    def test_truncation_can_be_refused(self, counter):
        window = ContextWindow(Budget(context_window=40, reserved_for_output=0), counter)
        messages = [chat(Role.USER, "x" * 400)]
        result = window.fit(messages, allow_truncation=False)
        assert not result.truncated

    def test_undroppable_overflow_raises(self, counter):
        window = ContextWindow(Budget(context_window=20, reserved_for_output=0), counter)
        with pytest.raises(BudgetExceededError) as info:
            window.fit([chat(Role.SYSTEM, "s" * 400)])
        assert info.value.required > info.value.available

    def test_report_describes_the_outcome(self, counter):
        window = ContextWindow(Budget(context_window=60, reserved_for_output=0), counter)
        result = window.fit([chat(Role.USER, "x" * 200) for _ in range(6)])
        assert "token(s)" in result.report()


class TestSummariser:
    def test_a_summary_replaces_the_dropped_turns(self):
        counter = CharacterCounter(chars_per_token=4.0)
        window = ContextWindow(Budget(context_window=120, reserved_for_output=0), counter)
        messages = [chat(Role.SYSTEM, "prompt")] + [
            chat(Role.USER, f"turn {i} " + "x" * 80) for i in range(6)
        ]
        result = window.fit(messages, summarizer=lambda dropped: f"[{len(dropped)} turns omitted]")
        assert result.summary is not None
        assert any("omitted" in m.content for m in result.messages)
        assert result.tokens <= window.budget.available

    def test_a_summary_too_large_to_fit_is_discarded(self):
        counter = CharacterCounter(chars_per_token=4.0)
        window = ContextWindow(Budget(context_window=60, reserved_for_output=0), counter)
        messages = [chat(Role.USER, "x" * 200) for _ in range(6)]
        result = window.fit(
            messages, allow_truncation=False, summarizer=lambda d: "y" * 5000
        )
        assert result.summary is None

    def test_the_summariser_receives_the_dropped_messages(self):
        seen = []
        counter = CharacterCounter(chars_per_token=4.0)
        window = ContextWindow(Budget(context_window=120, reserved_for_output=0), counter)
        messages = [chat(Role.USER, f"turn {i} " + "x" * 80) for i in range(6)]

        def summarise(dropped):
            seen.extend(m.content[:6] for m in dropped)
            return "summary"

        window.fit(messages, summarizer=summarise)
        assert seen and all(s.startswith("turn") for s in seen)


class TestSlidingWindow:
    @pytest.fixture
    def counter(self):
        return CharacterCounter(chars_per_token=4.0)

    def test_keeps_the_most_recent_that_fit(self, counter):
        window = ContextWindow(Budget(context_window=100, reserved_for_output=0), counter)
        messages = [chat(Role.USER, f"turn {i} " + "x" * 40) for i in range(20)]
        kept = window.sliding_window(messages)
        assert kept[-1].content.startswith("turn 19")
        assert len(kept) < 20

    def test_required_messages_always_survive(self, counter):
        window = ContextWindow(Budget(context_window=100, reserved_for_output=0), counter)
        messages = [chat(Role.SYSTEM, "prompt")] + [
            chat(Role.USER, "x" * 100) for _ in range(20)
        ]
        assert window.sliding_window(messages)[0].role is Role.SYSTEM

    def test_order_is_preserved(self, counter):
        window = ContextWindow(Budget(context_window=200, reserved_for_output=0), counter)
        messages = [chat(Role.USER, f"{i}") for i in range(10)]
        kept = window.sliding_window(messages)
        assert kept == sorted(kept, key=lambda m: int(m.content))

    def test_keep_last_is_honoured(self, counter):
        window = ContextWindow(Budget(context_window=200, reserved_for_output=0), counter)
        messages = [chat(Role.USER, f"turn {i} " + "x" * 20) for i in range(20)]
        kept = window.sliding_window(messages, keep_last=3)
        assert [m.content[:7] for m in kept[-3:]] == ["turn 17", "turn 18", "turn 19"]

    def test_impossible_requirement_raises(self, counter):
        window = ContextWindow(Budget(context_window=20, reserved_for_output=0), counter)
        with pytest.raises(BudgetExceededError):
            window.sliding_window([chat(Role.SYSTEM, "s" * 400)])

    def test_everything_fitting_keeps_everything(self, counter):
        window = ContextWindow(Budget(context_window=10000, reserved_for_output=0), counter)
        messages = [chat(Role.USER, f"{i}") for i in range(5)]
        assert window.sliding_window(messages) == messages


class TestSummaryConsistency:
    """The summary must describe exactly the messages that were dropped."""

    def test_summary_matches_the_final_dropped_set(self):
        counter = CharacterCounter(chars_per_token=4.0)
        window = ContextWindow(Budget(context_window=300, reserved_for_output=0), counter)
        messages = [chat(Role.SYSTEM, "You are a careful assistant.")]
        for i in range(12):
            messages.append(
                chat(
                    Role.USER,
                    f"question {i}: " + "detail " * 18,
                    priority=Priority.LOW if i < 6 else Priority.NORMAL,
                )
            )

        seen = []

        def summarise(dropped):
            seen.append(len(dropped))
            return f"[{len(dropped)} earlier turns omitted]"

        result = window.fit(messages, summarizer=summarise)
        assert result.summary == f"[{len(result.dropped)} earlier turns omitted]"

    def test_summariser_is_called_at_most_twice(self):
        counter = CharacterCounter(chars_per_token=4.0)
        window = ContextWindow(Budget(context_window=300, reserved_for_output=0), counter)
        messages = [chat(Role.USER, f"turn {i} " + "x" * 80) for i in range(14)]

        calls = []
        window.fit(messages, summarizer=lambda d: calls.append(len(d)) or f"[{len(d)}]")
        assert len(calls) <= 2
