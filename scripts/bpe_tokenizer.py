"""
Utilities to encode and decode Hindi text with the trained BPE merges.

Example usage:

    tokenizer = BPETokenizer.from_files(
        merges_path=Path("artifacts/merges.txt"),
        vocab_path=Path("artifacts/vocab.json"),
    )
    token_ids = tokenizer.encode("वाराणसी की सुबह अद्भुत होती है।")
    restored_text = tokenizer.decode(token_ids)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


WORD_BOUNDARY = "</w>"
WHITESPACE_TOKENS = {" ", "\n", "\t"}
DEFAULT_UNK = "<unk>"


def load_merges(path: Path) -> List[Tuple[str, str]]:
    merges: List[Tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"Invalid merge line: {line}")
            merges.append((parts[0], parts[1]))
    return merges


def load_vocab(path: Path) -> Dict[str, int]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("Vocabulary JSON must map token -> index.")
    return {str(token): int(idx) for token, idx in data.items()}


def get_pairs(symbols: Sequence[str]) -> set[Tuple[str, str]]:
    return {(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)}


def merge_pair(symbols: Sequence[str], pair: Tuple[str, str]) -> Tuple[str, ...]:
    merged: List[str] = []
    i = 0
    while i < len(symbols):
        if i < len(symbols) - 1 and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
            merged.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return tuple(merged)


@dataclass
class BPETokenizer:
    merge_ranks: Dict[Tuple[str, str], int]
    token_to_id: Dict[str, int]
    id_to_token: Dict[int, str]
    unk_id: int

    @classmethod
    def from_files(cls, merges_path: Path, vocab_path: Path) -> "BPETokenizer":
        merges = load_merges(merges_path)
        vocab = load_vocab(vocab_path)
        merge_ranks = {pair: idx for idx, pair in enumerate(merges)}
        id_to_token = {idx: token for token, idx in vocab.items()}
        if DEFAULT_UNK not in vocab:
            raise ValueError(f"Vocabulary missing required token {DEFAULT_UNK}")
        return cls(
            merge_ranks=merge_ranks,
            token_to_id=vocab,
            id_to_token=id_to_token,
            unk_id=vocab[DEFAULT_UNK],
        )

    def _apply_bpe(self, word: str) -> List[str]:
        if not word:
            return []

        symbols: Tuple[str, ...] = tuple(word) + (WORD_BOUNDARY,)
        pairs = get_pairs(symbols)
        while pairs:
            candidates = [
                (self.merge_ranks[pair], pair) for pair in pairs if pair in self.merge_ranks
            ]
            if not candidates:
                break
            _, best_pair = min(candidates, key=lambda item: item[0])
            symbols = merge_pair(symbols, best_pair)
            if len(symbols) == 1:
                break
            pairs = get_pairs(symbols)
        return list(symbols)

    def encode(self, text: str) -> List[int]:
        token_ids: List[int] = []
        for chunk in re.findall(r"\S+|\s+", text):
            if chunk.isspace():
                for char in chunk:
                    token_ids.append(self.token_to_id.get(char, self.unk_id))
                continue

            for token in self._apply_bpe(chunk):
                token_ids.append(self.token_to_id.get(token, self.unk_id))

        return token_ids

    def decode(self, token_ids: Iterable[int]) -> str:
        parts: List[str] = []
        buffer = ""
        for token_id in token_ids:
            token = self.id_to_token.get(token_id, DEFAULT_UNK)
            if token in WHITESPACE_TOKENS:
                if buffer:
                    parts.append(buffer)
                    buffer = ""
                parts.append(token)
                continue

            if token.endswith(WORD_BOUNDARY):
                buffer += token[: -len(WORD_BOUNDARY)]
                parts.append(buffer)
                buffer = ""
            else:
                buffer += token

        if buffer:
            parts.append(buffer)

        return "".join(parts)


def demo() -> None:
    base_dir = Path(__file__).resolve().parents[1]
    tokenizer = BPETokenizer.from_files(
        merges_path=base_dir / "artifacts" / "merges.txt",
        vocab_path=base_dir / "artifacts" / "vocab.json",
    )
    sample = "वाराणसी की सुबह अद्भुत होती है।\nयह अनुभव यात्रियों की स्मृतियों में बस जाता है।"
    ids = tokenizer.encode(sample)
    print("Encoded IDs:", ids[:32], "..." if len(ids) > 32 else "")
    restored = tokenizer.decode(ids)
    print("Restored text matches:", restored == sample)


if __name__ == "__main__":
    demo()

