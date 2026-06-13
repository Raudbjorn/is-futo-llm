"""Synthetic misspelling generation for Icelandic autocorrect training.

Five error types:
1. Transposition — swap two adjacent characters
2. Deletion — drop a random character
3. Insertion — insert a random adjacent key
4. Proximity substitution — replace a character with an adjacent key
5. Phonetic/grammatical — Icelandic-specific confusions
"""

import random

from is_futo_llm.keyboard_layout import KeyboardLayout

PHONETIC_RULES = [
    ("ý", "í"),
    ("í", "ý"),
    ("y", "i"),
    ("i", "y"),
    ("nn", "n"),
    ("n", "nn"),
    ("hv", "kv"),
    ("kv", "hv"),
    ("rn", "dn"),
    ("dn", "rn"),
    ("ð", ""),  # dropped ð in casual spelling
    ("au", "ö"),
    ("ei", "ey"),
    ("ey", "ei"),
]


def apply_transposition(word: str) -> str | None:
    if len(word) < 2:
        return None
    i = random.randint(0, len(word) - 2)
    chars = list(word)
    chars[i], chars[i + 1] = chars[i + 1], chars[i]
    result = "".join(chars)
    return result if result != word else None


def apply_deletion(word: str) -> str | None:
    if len(word) < 3:
        return None
    i = random.randint(0, len(word) - 1)
    return word[:i] + word[i + 1 :]


def apply_insertion(word: str, keyboard: KeyboardLayout) -> str | None:
    if not word:
        return None
    i = random.randint(0, len(word) - 1)
    char = word[i].lower()
    neighbors = keyboard.get_adjacent_keys(char)
    if not neighbors:
        return None
    insert_char = random.choice(neighbors)
    pos = random.randint(i, i + 1)
    return word[:pos] + insert_char + word[pos:]


def apply_proximity(word: str, keyboard: KeyboardLayout) -> str | None:
    if not word:
        return None
    candidates = [(i, c) for i, c in enumerate(word) if keyboard.get_adjacent_keys(c.lower())]
    if not candidates:
        return None
    i, c = random.choice(candidates)
    neighbors = keyboard.get_adjacent_keys(c.lower())
    replacement = random.choice(neighbors)
    if c.isupper():
        replacement = replacement.upper()
    result = word[:i] + replacement + word[i + 1 :]
    return result if result != word else None


def apply_phonetic(word: str) -> str | None:
    word_lower = word.lower()
    applicable = [(old, new) for old, new in PHONETIC_RULES if old in word_lower]
    if not applicable:
        return None
    old, new = random.choice(applicable)
    idx = word_lower.find(old)
    if idx == -1:
        return None
    original_case = word[idx : idx + len(old)]
    if original_case[0].isupper():
        new = new.capitalize() if new else new
    return word[:idx] + new + word[idx + len(old) :]


ERROR_TYPES = ["transposition", "deletion", "insertion", "proximity", "phonetic"]
ERROR_WEIGHTS = [0.2, 0.15, 0.15, 0.3, 0.2]


def generate_misspelling(
    word: str,
    keyboard: KeyboardLayout,
    error_type: str | None = None,
) -> str | None:
    """Generate a single misspelling of a word. Returns None if no error could be applied."""
    if error_type is None:
        error_type = random.choices(ERROR_TYPES, weights=ERROR_WEIGHTS, k=1)[0]

    if error_type == "transposition":
        return apply_transposition(word)
    elif error_type == "deletion":
        return apply_deletion(word)
    elif error_type == "insertion":
        return apply_insertion(word, keyboard)
    elif error_type == "proximity":
        return apply_proximity(word, keyboard)
    elif error_type == "phonetic":
        return apply_phonetic(word)
    return None


def misspell_word(word: str, keyboard: KeyboardLayout, max_attempts: int = 5) -> str | None:
    """Try to generate a misspelling, retrying with different error types if needed."""
    for _ in range(max_attempts):
        result = generate_misspelling(word, keyboard)
        if result is not None and result != word:
            return result
    return None
