"""Example-driven smoke tests for the Hindi BPE tokenizer."""

from __future__ import annotations

from pathlib import Path

from scripts.bpe_tokenizer import BPETokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MERGES_PATH = PROJECT_ROOT / "artifacts" / "merges.txt"
VOCAB_PATH = PROJECT_ROOT / "artifacts" / "vocab.json"


def load_tokenizer() -> BPETokenizer:
    assert MERGES_PATH.exists(), f"Missing merges file at {MERGES_PATH}"
    assert VOCAB_PATH.exists(), f"Missing vocab file at {VOCAB_PATH}"
    return BPETokenizer.from_files(MERGES_PATH, VOCAB_PATH)


def assert_round_trip(sample: str, tokenizer: BPETokenizer) -> None:
    token_ids = tokenizer.encode(sample)
    decoded = tokenizer.decode(token_ids)
    print("--- Example ---")
    print(sample)
    print("Token IDs:", token_ids[:32], "..." if len(token_ids) > 32 else "")
    print("Decoded :", decoded)
    assert decoded == sample


def test_basic_sentence():
    tokenizer = load_tokenizer()
    assert_round_trip("वाराणसी की सुबह अद्भुत होती है।", tokenizer)


def test_whitespace_and_newlines():
    tokenizer = load_tokenizer()
    sample = "दिल्ली की गलियाँ\nमधुर सुगंध से भरी हैं।\n\nसांझ में शांति मिलती है।"
    assert_round_trip(sample, tokenizer)


def test_mixed_synthetic_terms():
    tokenizer = load_tokenizer()
    sample = "ऋशॉयृमॅथा और घॅज्ञूज्ञाठोशुठॉ परियोजना पर चर्चा हुई।"
    assert_round_trip(sample, tokenizer)

