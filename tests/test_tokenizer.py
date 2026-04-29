"""Tests for the SentencePiece tokenizer configuration and utilities."""

import pytest

from is_futo_llm.tokenizer import (
    CHAR_TOKENS,
    CONTROL_TOKENS,
    SPECIAL_TOKENS,
    get_user_defined_symbols,
)


def test_char_tokens_count():
    assert len(CHAR_TOKENS) == 26


def test_char_tokens_az():
    assert CHAR_TOKENS[0] == "<CHAR_A>"
    assert CHAR_TOKENS[25] == "<CHAR_Z>"


def test_control_tokens():
    assert "<XBU>" in CONTROL_TOKENS
    assert "<XBC>" in CONTROL_TOKENS
    assert "<XEC>" in CONTROL_TOKENS
    assert "<XC0>" in CONTROL_TOKENS


def test_special_tokens_total():
    assert len(SPECIAL_TOKENS) == 30  # 26 CHAR + 4 control


def test_user_defined_symbols_format():
    symbols = get_user_defined_symbols()
    parts = symbols.split(",")
    assert len(parts) == 30
    assert parts[0] == "<CHAR_A>"
    assert parts[25] == "<CHAR_Z>"
    assert "<XBU>" in parts


class TestICelandicChars:
    """Test that Icelandic characters are handled correctly."""

    ICELANDIC_CHARS = "áéíóúýðþæö"
    ICELANDIC_UPPER = "ÁÉÍÓÚÝÐÞÆÖ"

    def test_all_icelandic_chars_present(self):
        for c in self.ICELANDIC_CHARS:
            assert ord(c) > 127, f"{c} should be non-ASCII"

    def test_nfc_normalization(self):
        import unicodedata
        # NFC form of á should be single codepoint
        nfc = unicodedata.normalize("NFC", "á")
        assert len(nfc) == 1
        # NFD would be 2 codepoints (a + combining accent)
        nfd = unicodedata.normalize("NFD", "á")
        assert len(nfd) == 2
