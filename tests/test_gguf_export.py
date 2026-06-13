"""Tests for GGUF export metadata configuration."""

from is_futo_llm.gguf_export import FUTO_FEATURES


def test_futo_features_string():
    assert "base_v1" in FUTO_FEATURES
    assert "inverted_space" in FUTO_FEATURES
    assert "xbu_char_autocorrect_v1" in FUTO_FEATURES
    assert "lora_finetunable_v1" in FUTO_FEATURES


def test_features_space_separated():
    parts = FUTO_FEATURES.split(" ")
    assert len(parts) == 4
