import pytest

from token_budget import (
    CharacterCounter,
    ExactCounter,
    HeuristicCounter,
    WordCounter,
    get_counter,
    with_safety_margin,
)

PROSE = "The quarterly report shows a steady increase in revenue across regions."
CODE = "def f(x): return [i*2 for i in range(x) if i % 3 == 0]"


class TestContract:
    @pytest.mark.parametrize(
        "counter", [CharacterCounter(), WordCounter(), HeuristicCounter()]
    )
    def test_empty_text_is_zero(self, counter):
        assert counter.count("") == 0

    @pytest.mark.parametrize(
        "counter", [CharacterCounter(), WordCounter(), HeuristicCounter()]
    )
    def test_any_content_costs_at_least_one(self, counter):
        assert counter.count("a") >= 1

    @pytest.mark.parametrize(
        "counter", [CharacterCounter(), WordCounter(), HeuristicCounter()]
    )
    def test_longer_text_never_counts_less(self, counter):
        assert counter.count(PROSE * 3) >= counter.count(PROSE)

    @pytest.mark.parametrize(
        "counter", [CharacterCounter(), WordCounter(), HeuristicCounter()]
    )
    def test_count_all_sums(self, counter):
        assert counter.count_all([PROSE, CODE]) == counter.count(PROSE) + counter.count(CODE)

    @pytest.mark.parametrize(
        "counter", [CharacterCounter(), WordCounter(), HeuristicCounter()]
    )
    def test_fits_agrees_with_count(self, counter):
        total = counter.count(PROSE)
        assert counter.fits(PROSE, total)
        assert not counter.fits(PROSE, total - 1)


class TestCharacterCounter:
    def test_four_chars_per_token(self):
        assert CharacterCounter(chars_per_token=4.0).count("a" * 40) == 10

    def test_ratio_is_configurable(self):
        assert CharacterCounter(chars_per_token=2.0).count("a" * 40) == 20

    def test_invalid_ratio_rejected(self):
        with pytest.raises(ValueError, match="positive"):
            CharacterCounter(chars_per_token=0)


class TestWordCounter:
    def test_scales_with_word_count(self):
        assert WordCounter(tokens_per_word=1.0).count("one two three") == 3

    def test_default_ratio_exceeds_one(self):
        assert WordCounter().count("one two three") > 3

    def test_invalid_ratio_rejected(self):
        with pytest.raises(ValueError, match="positive"):
            WordCounter(tokens_per_word=0)


class TestHeuristicCounter:
    def test_punctuation_counts_separately(self):
        counter = HeuristicCounter()
        assert counter.count("a, b") > counter.count("a b")

    def test_long_words_split_into_subwords(self):
        """A 20-letter word is several tokens, not one."""
        counter = HeuristicCounter(subword_length=5)
        assert counter.count("internationalisation") >= 4

    def test_short_words_are_one_token(self):
        assert HeuristicCounter().count("cat") == 1

    def test_cjk_counts_per_character(self):
        assert HeuristicCounter().count("日本語です") == 5

    def test_dense_code_costs_more_than_prose_of_the_same_length(self):
        """The flat character ratio gets this backwards."""
        counter = HeuristicCounter()
        prose = "aaaa bbbb cccc dddd eeee ffff"
        dense = "a[0],b[1];c{2}:d(3)|e<4>=f~5"
        assert len(dense) <= len(prose) + 2
        assert counter.count(dense) > counter.count(prose)

    def test_overhead_multiplier(self):
        plain = HeuristicCounter().count(PROSE)
        padded = HeuristicCounter(overhead=2.0).count(PROSE)
        assert padded == pytest.approx(plain * 2, abs=1)

    @pytest.mark.parametrize(
        "kwargs,message",
        [({"subword_length": 0}, "subword_length"), ({"overhead": 0}, "overhead")],
    )
    def test_invalid_parameters_rejected(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            HeuristicCounter(**kwargs)


class TestExactCounter:
    def test_delegates_to_the_tokenizer(self):
        assert ExactCounter(lambda text: text.split()).count("one two three") == 3

    def test_empty_text_does_not_call_the_tokenizer(self):
        calls = []

        def encode(text):
            calls.append(text)
            return []

        assert ExactCounter(encode).count("") == 0
        assert calls == []


class TestRegistry:
    def test_lookup(self):
        assert isinstance(get_counter("heuristic"), HeuristicCounter)

    def test_default_is_the_heuristic(self):
        assert isinstance(get_counter(), HeuristicCounter)

    def test_unknown_name_rejected(self):
        with pytest.raises(ValueError, match="unknown counter"):
            get_counter("tiktoken")


class TestSafetyMargin:
    def test_over_reports(self):
        """Under-reporting overflows the window; over-reporting wastes a little."""
        base = HeuristicCounter()
        padded = with_safety_margin(base, 0.2)
        assert padded.count(PROSE) > base.count(PROSE)

    def test_empty_stays_zero(self):
        assert with_safety_margin(HeuristicCounter(), 0.5).count("") == 0

    def test_zero_margin_matches_the_base(self):
        base = HeuristicCounter()
        assert with_safety_margin(base, 0.0).count(PROSE) == base.count(PROSE)

    def test_negative_margin_rejected(self):
        with pytest.raises(ValueError, match="negative"):
            with_safety_margin(HeuristicCounter(), -0.1)
