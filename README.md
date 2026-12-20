# token-budget

Count tokens and fit a conversation into a context window — by priority, not
just by recency.

## Problem

Three things go wrong with LLM context windows, and all three fail at request
time, after you have already built the prompt:

1. **Counting is estimated badly.** "4 characters per token" is roughly right
   for English prose and wrong for code, for dense punctuation, and for CJK.
2. **Per-message overhead is forgotten.** A chat API spends tokens on role
   markers and separators. The prompt "fits" and the request still overflows.
3. **The reply has nowhere to go.** The input fills the window exactly, and
   the model has no room to answer.

Then, when something must be cut, the usual policy is "drop the oldest" —
which throws away the system prompt and keeps the last pleasantry.

## What it provides

- **Four counters** — character ratio, word ratio, a segmenting heuristic, and
  a wrapper for a real tokenizer. The estimators exist for planning time, when
  the model's package is not available.
- **`with_safety_margin`**, because the error is asymmetric: under-reporting
  overflows the window, over-reporting wastes a little space.
- **Per-message overhead and a reply allowance**, charged explicitly.
- **Priority-based fitting** — `CRITICAL` never drops, `LOW` goes first, and
  `pinned` survives whatever its priority.
- **Truncation preferred over dropping** when shrinking one message is enough.
- **Optional summarisation** of what was dropped, with room made for it.
- **A sliding window** for plain chat, where recency really is the right proxy.

## Install

```bash
pip install -e ".[dev]"
```

Requires Python 3.10+. No runtime dependencies.

## Counting

```python
from token_budget import HeuristicCounter

counter = HeuristicCounter()
counter.count("The quarterly report shows a steady increase.")   # 12  (45 chars)
counter.count("a[0],b[1];c{2}:d(3)|e<4>")                        # 24  (24 chars)
counter.count("internationalisation")                            #  4  (20 chars)
counter.count("日本語です")                                        #  5  ( 5 chars)
```

The second line is the point: a flat ratio would call those 24 characters six
tokens. Punctuation is its own token, long words split into subwords, and CJK
characters count individually.

In production, wrap the real thing:

```python
from token_budget import ExactCounter
import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4")
counter = ExactCounter(encoding.encode)
```

And when you must estimate, estimate high:

```python
from token_budget import with_safety_margin
safe = with_safety_margin(HeuristicCounter(), margin=0.15)
```

## Budgeting

```python
from token_budget import Budget, ContextWindow

budget = Budget(context_window=8192, reserved_for_output=1024)
budget.available        # 7168 — what the input may use

window = ContextWindow(budget, counter)
window.fits(messages)
window.count(messages)  # includes per-message overhead and the reply allowance
```

`Budget` refuses to be constructed if the reservations leave nothing for
input — better to fail there than at request time.

## Fitting

```python
from token_budget import Message, Priority, Role

messages = [
    Message(Role.SYSTEM, "You are a careful assistant."),            # CRITICAL
    *[Message(Role.USER, f"question {i}", priority=Priority.LOW)
      for i in range(6)],
    *[Message(Role.USER, f"question {i}") for i in range(6, 12)],    # NORMAL
    Message(Role.USER, "what was my first question?", pinned=True),
]

result = window.fit(messages, summarizer=lambda dropped: f"[{len(dropped)} turns omitted]")
print(result.report())
```

```
9 message(s), 296 token(s), 6 dropped, summarised
  system    p1     '[6 turnos anteriores omitidos]'
  system    p0     'You are a careful assistant.'
  user      p2     'pergunta 6: ...'
  ...
  user      p2 PIN 'qual era minha primeira pergunta?'
```

The system prompt and the pinned message survived; the six `LOW` turns went
first; a summary took their place. A system message defaults to `CRITICAL`,
since dropping a system prompt changes the model's behaviour far more than
dropping a turn of chat.

The order of operations, cheapest loss first:

1. Already fits → change nothing.
2. Drop droppable messages, lowest priority first, oldest first within a
   priority — **unless truncating one message would be enough**, in which case
   truncate it instead. Losing part of a message beats losing all of it.
3. Summarise what was dropped, dropping further to make room for the summary
   if needed — a summary of six turns is worth more than one more raw turn.
4. Truncate the longest remaining droppable message.
5. If the undroppable messages alone exceed the budget, raise
   `BudgetExceededError`.

### Sliding window

For plain chat, where recency is a fair proxy for relevance:

```python
window.sliding_window(messages, keep_last=3)
```

Keeps every required message, guarantees the last three turns, then fills
backwards with as much history as fits.

### Truncating text exactly

```python
from token_budget import truncate_text

truncate_text(long_text, counter, limit=500)
truncate_text(log_output, counter, limit=500, from_end=True)   # keep the tail
```

Binary search on length, not a character estimate, so the result honours the
limit for *any* counter — including an exact tokenizer whose behaviour no
ratio predicts.

## Architecture

| Module        | Responsibility                                                   |
| ------------- | ---------------------------------------------------------------- |
| `counting.py` | Counters, the registry, the safety margin.                          |
| `messages.py` | `Message`, `Role`, `Priority`, per-message overhead accounting.       |
| `window.py`   | `Budget`, `ContextWindow`, fitting, truncation, sliding window.       |

```
src/token_budget/
    __init__.py   counting.py   messages.py   window.py
tests/
    test_counting.py   test_window.py
```

## Tests

```bash
pytest
```

84 tests. Several exist because they caught real bugs: the drop order was
inverted, so `HIGH` priority was discarded before `LOW`; messages were removed
by value, so two identical turns were dropped as a pair; a lone long message
was dropped entirely when truncating it would have kept the start; the summary
was discarded rather than making room for it; and the summary described five
turns when a sixth was dropped afterwards to fit the summary itself — the
summariser is now re-run once against the final set, and a test pins it to at
most two calls.

## Known limitations

- **Estimates are estimates.** `HeuristicCounter` tracks a byte-pair tokenizer's
  behaviour but is not exact; use `ExactCounter` where the count must be right,
  and `with_safety_margin` where it cannot be.
- **Overhead constants are approximate.** `TOKENS_PER_MESSAGE = 4` matches
  common chat APIs; verify against yours.
- **No tool-call or image accounting.** Function schemas and image inputs cost
  tokens that are not modelled here.
- **Truncation cuts at a character boundary**, which can split a word or break
  mid-sentence. It does not try to cut at a sensible place.
- **The summariser is yours.** This decides *when* to summarise and makes room
  for the result; producing the summary is the caller's job, and it may be
  called twice.
- **Single conversation, in memory.** No streaming, no persistence, no
  cross-request accounting.

## License

MIT — see [LICENSE](LICENSE).
