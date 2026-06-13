"""Tests for autocorrect XBU/XBC/XEC formatting."""

import pytest

from is_futo_llm.autocorrect_format import word_to_char_tokens


class TestWordToCharTokens:
    def test_basic_ascii(self):
        tokens = word_to_char_tokens("hello")
        assert tokens == ["<CHAR_H>", "<CHAR_E>", "<CHAR_L>", "<CHAR_L>", "<CHAR_O>"]

    def test_uppercase(self):
        tokens = word_to_char_tokens("Hello")
        assert tokens == ["<CHAR_H>", "<CHAR_E>", "<CHAR_L>", "<CHAR_L>", "<CHAR_O>"]

    def test_icelandic_special_chars_skipped(self):
        # ð, þ, æ, ö are not A-Z so they should be skipped
        tokens = word_to_char_tokens("þetta")
        assert tokens == ["<CHAR_E>", "<CHAR_T>", "<CHAR_T>", "<CHAR_A>"]

    def test_mixed_icelandic(self):
        tokens = word_to_char_tokens("Reykjavík")
        # á, í are not A-Z, so skipped; R, e, y, k, j, a, v, k → CHAR tokens
        expected = ["<CHAR_R>", "<CHAR_E>", "<CHAR_Y>", "<CHAR_K>", "<CHAR_J>",
                    "<CHAR_A>", "<CHAR_V>", "<CHAR_K>"]
        assert tokens == expected

    def test_empty(self):
        assert word_to_char_tokens("") == []

    def test_all_special(self):
        # Word with only Icelandic special chars → no CHAR tokens
        tokens = word_to_char_tokens("ðæö")
        assert tokens == []
