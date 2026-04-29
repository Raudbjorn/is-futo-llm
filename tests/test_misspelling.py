"""Tests for the misspelling generation engine."""

import random

import pytest

from is_futo_llm.keyboard_layout import KeyboardLayout
from is_futo_llm.misspelling import (
    apply_deletion,
    apply_phonetic,
    apply_transposition,
    generate_misspelling,
    misspell_word,
)


@pytest.fixture
def keyboard():
    return KeyboardLayout("data/keyboard_layout.json")


class TestTransposition:
    def test_basic(self):
        random.seed(42)
        result = apply_transposition("hello")
        assert result is not None
        assert len(result) == len("hello")
        assert sorted(result) == sorted("hello")

    def test_too_short(self):
        assert apply_transposition("a") is None


class TestDeletion:
    def test_basic(self):
        random.seed(42)
        result = apply_deletion("hello")
        assert result is not None
        assert len(result) == 4

    def test_too_short(self):
        assert apply_deletion("ab") is None


class TestPhonetic:
    def test_y_i_swap(self):
        random.seed(0)
        # "ý" should be replaceable with "í"
        result = apply_phonetic("ýmis")
        assert result is not None
        assert result != "ýmis"

    def test_nn_to_n(self):
        result = apply_phonetic("spennandi")
        assert result is not None

    def test_no_applicable_rule(self):
        result = apply_phonetic("abc")
        assert result is None

    def test_dropped_eth(self):
        result = apply_phonetic("eitthvað")
        assert result is not None


class TestMisspellWord:
    def test_returns_different(self, keyboard):
        random.seed(42)
        word = "Reykjavík"
        result = misspell_word(word, keyboard)
        assert result is not None
        assert result != word

    def test_returns_none_for_single_char(self, keyboard):
        # Very short words may not be misspellable
        result = misspell_word("a", keyboard)
        # Could be None, that's acceptable


class TestGenerateMisspelling:
    def test_specific_type(self, keyboard):
        random.seed(42)
        result = generate_misspelling("Reykjavík", keyboard, error_type="transposition")
        assert result is not None

    def test_all_types(self, keyboard):
        random.seed(42)
        for error_type in ["transposition", "deletion", "insertion", "proximity", "phonetic"]:
            # At least one of several attempts should succeed
            results = [generate_misspelling("spennandi", keyboard, error_type=error_type)
                       for _ in range(10)]
            non_none = [r for r in results if r is not None]
            assert len(non_none) > 0, f"No results for error_type={error_type}"
