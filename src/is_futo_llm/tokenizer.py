"""SentencePiece tokenizer utilities for the FUTO keyboard LM."""

import struct
from pathlib import Path

import sentencepiece as spm

CHAR_TOKENS = [f"<CHAR_{chr(c)}>" for c in range(ord("A"), ord("Z") + 1)]
CONTROL_TOKENS = ["<XBU>", "<XBC>", "<XEC>", "<XC0>"]
SPECIAL_TOKENS = CHAR_TOKENS + CONTROL_TOKENS


def get_user_defined_symbols() -> str:
    """Return comma-separated special tokens for SentencePiece training."""
    return ",".join(SPECIAL_TOKENS)


def train_tokenizer(
    input_path: str,
    model_prefix: str,
    vocab_size: int = 15008,
) -> None:
    """Train a SentencePiece unigram tokenizer with FUTO keyboard special tokens."""
    spm.SentencePieceTrainer.train(
        input=input_path,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_type="unigram",
        normalization_rule_name="nfc",
        treat_whitespace_as_suffix=True,
        byte_fallback=True,
        user_defined_symbols=get_user_defined_symbols(),
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        num_threads=8,
    )


def load_tokenizer(model_path: str) -> spm.SentencePieceProcessor:
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)
    return sp


def verify_char_contiguity(sp: spm.SentencePieceProcessor) -> bool:
    """Verify CHAR_A..CHAR_Z have consecutive token IDs (required by FUTO native code)."""
    base_id = sp.piece_to_id("<CHAR_A>")
    if base_id == sp.unk_id():
        raise ValueError("<CHAR_A> not found in tokenizer vocabulary")
    for i, token in enumerate(CHAR_TOKENS):
        actual_id = sp.piece_to_id(token)
        expected_id = base_id + i
        if actual_id != expected_id:
            raise ValueError(
                f"{token} has id {actual_id}, expected {expected_id} "
                f"(base CHAR_A={base_id})"
            )
    return True


def get_tokenizer_bytes(model_path: str) -> bytes:
    """Read the raw .model file bytes for embedding in GGUF metadata."""
    return Path(model_path).read_bytes()


def char_token_id(sp: spm.SentencePieceProcessor, letter: str) -> int:
    """Get the token ID for a CHAR token given a letter (a-z or A-Z)."""
    token = f"<CHAR_{letter.upper()}>"
    tid = sp.piece_to_id(token)
    if tid == sp.unk_id():
        raise ValueError(f"CHAR token {token} not found in vocabulary")
    return tid


def encode_with_special(sp: spm.SentencePieceProcessor, text: str) -> list[int]:
    """Encode text, preserving special tokens."""
    return sp.encode(text, out_type=int)


def decode_ids(sp: spm.SentencePieceProcessor, ids: list[int]) -> str:
    return sp.decode(ids)
