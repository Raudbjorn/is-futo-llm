"""XBU/XBC/XEC autocorrect formatting for the FUTO keyboard.

Format: <XBU><CHAR_T><CHAR_X><CHAR_E><CHAR_T><XBC>correct text <XEC>

The CHAR tokens encode what the user typed (only A-Z, since the FUTO app
hardcodes 26 CHAR tokens). The correction target between XBC and XEC is
the correct word tokenized normally via SentencePiece.
"""

import sentencepiece as spm


def word_to_char_tokens(word: str) -> list[str]:
    """Convert a word to CHAR token strings, keeping only A-Z letters."""
    tokens = []
    for c in word:
        upper = c.upper()
        if "A" <= upper <= "Z":
            tokens.append(f"<CHAR_{upper}>")
    return tokens


def format_correction_pair(
    misspelled: str,
    correct: str,
    sp: spm.SentencePieceProcessor,
) -> list[int]:
    """Format a single correction as token IDs: <XBU> CHAR... <XBC> correct <XEC>."""
    xbu_id = sp.piece_to_id("<XBU>")
    xbc_id = sp.piece_to_id("<XBC>")
    xec_id = sp.piece_to_id("<XEC>")

    char_ids = []
    for ct in word_to_char_tokens(misspelled):
        cid = sp.piece_to_id(ct)
        if cid != sp.unk_id():
            char_ids.append(cid)

    # The correct word is tokenized normally (includes Icelandic special chars)
    correct_with_space = correct + " "
    correct_ids = sp.encode(correct_with_space, out_type=int)

    return [xbu_id] + char_ids + [xbc_id] + correct_ids + [xec_id]


def format_correction_labels(
    token_ids: list[int],
    sp: spm.SentencePieceProcessor,
    mask_input: bool = True,
) -> list[int]:
    """Create labels for a correction sequence, optionally masking XBU..XBC with -100."""
    xbc_id = sp.piece_to_id("<XBC>")
    labels = list(token_ids)
    if mask_input:
        found_xbc = False
        for i in range(len(labels)):
            if labels[i] == xbc_id:
                found_xbc = True
                labels[i] = -100
                continue
            if not found_xbc:
                labels[i] = -100
    return labels
