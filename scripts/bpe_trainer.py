"""
Train a Byte Pair Encoding (BPE) tokenizer on a Hindi corpus.

The implementation mirrors the original Shennrich et al. algorithm used in
subword-nmt: we keep a frequency dictionary of word spellings (as tuples of
symbols) and iteratively merge the most frequent adjacent symbol pair. Each
merge introduces a new token, which we append to the growing vocabulary until
the requested size is reached or no further merges are possible.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


Symbol = str
Word = Tuple[Symbol, ...]
Pair = Tuple[Symbol, Symbol]

WORD_BOUNDARY = "</w>"
SPECIAL_SYMBOLS: List[Symbol] = ["<pad>", "<unk>", " ", "\n", "\t"]


def normalize_whitespace(lines: Iterable[str]) -> Iterable[str]:
    for line in lines:
        yield " ".join(line.strip().split())


def read_corpus_words(path: Path, limit: int | None = None) -> Counter[Word]:
    """
    Convert raw text into a frequency dictionary of symbol tuples.

    We treat each whitespace-delimited token as a word and append </w> to mark
    boundaries, matching common BPE practice.
    """
    vocab: Counter[Word] = Counter()
    total_words = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_idx, line in enumerate(normalize_whitespace(handle), start=1):
            if limit is not None and line_idx > limit:
                break
            if not line:
                continue
            for word in line.split():
                if not word:
                    continue
                symbols = tuple(list(word) + [WORD_BOUNDARY])
                vocab[symbols] += 1
                total_words += 1

    if not vocab:
        raise ValueError(f"No tokens found in {path}")

    print(f"Loaded {len(vocab)} unique words ({total_words} tokens) from {path}")
    return vocab


def get_stats(vocab: Dict[Word, int]) -> Dict[Pair, int]:
    """Compute pair frequencies aggregated over the vocabulary."""
    pairs: Dict[Pair, int] = defaultdict(int)
    for word, freq in vocab.items():
        if len(word) < 2:
            continue
        prev = word[0]
        for symbol in word[1:]:
            pairs[(prev, symbol)] += freq
            prev = symbol
    return pairs


def merge_vocab(pair: Pair, vocab: Dict[Word, int]) -> Dict[Word, int]:
    """
    Perform the merge for the supplied pair across the vocabulary.

    Implemented with a compiled regex for speed: we join each tuple of symbols
    with spaces, replace occurrences of the target bigram (also space-joined),
    and split back into tuples.
    """
    pattern = re.compile(r"(?<!\S)" + re.escape(" ".join(pair)) + r"(?!\S)")
    replacement = "".join(pair)
    new_vocab: Dict[Word, int] = {}
    for word, freq in vocab.items():
        word_str = " ".join(word)
        merged = pattern.sub(replacement, word_str)
        new_vocab[tuple(merged.split(" "))] = freq
    return new_vocab


def collect_initial_symbols(vocab: Dict[Word, int]) -> List[Symbol]:
    symbols = set()
    for word in vocab:
        symbols.update(word)
    # deterministic ordering: sort but ensure WORD_BOUNDARY comes last
    sorted_symbols = sorted(symbols - {WORD_BOUNDARY})
    sorted_symbols.append(WORD_BOUNDARY)
    return sorted_symbols


def train_bpe(
    vocab: Dict[Word, int],
    target_vocab_size: int,
    min_pair_frequency: int = 2,
) -> Tuple[List[Pair], List[Symbol]]:
    merges: List[Pair] = []
    symbol_list: List[Symbol] = collect_initial_symbols(vocab)
    symbol_set = set(symbol_list)

    iteration = 0
    while len(symbol_list) < target_vocab_size:
        iteration += 1
        stats = get_stats(vocab)
        if not stats:
            print("No more pairs to merge.")
            break

        best_pair, best_freq = max(stats.items(), key=lambda item: item[1])
        if best_freq < min_pair_frequency:
            print(
                f"Stopping at iteration {iteration}: most frequent pair "
                f"{best_pair} occurs {best_freq} times (< {min_pair_frequency})."
            )
            break

        merges.append(best_pair)
        new_symbol = "".join(best_pair)
        if new_symbol not in symbol_set:
            symbol_set.add(new_symbol)
            symbol_list.append(new_symbol)

        vocab = merge_vocab(best_pair, vocab)

        if iteration % 100 == 0 or len(symbol_list) >= target_vocab_size:
            print(
                f"Iteration {iteration:>5}: merged {best_pair} "
                f"(freq={best_freq}), vocab size={len(symbol_list)}"
            )

    print(f"Total merges learned: {len(merges)}; final vocab size={len(symbol_list)}")
    return merges, symbol_list


def write_merges(path: Path, merges: Sequence[Pair]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("#version: 0.2\n")
        for left, right in merges:
            handle.write(f"{left} {right}\n")


def write_vocab(path: Path, symbols: Sequence[Symbol]) -> None:
    ordered_symbols: List[Symbol] = list(symbols)
    for symbol in SPECIAL_SYMBOLS:
        if symbol not in ordered_symbols:
            ordered_symbols.append(symbol)
    vocab_dict = {symbol: idx for idx, symbol in enumerate(ordered_symbols)}
    with path.open("w", encoding="utf-8") as handle:
        json.dump(vocab_dict, handle, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the training corpus (one line per sample).",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=6000,
        help="Desired vocabulary size (default: 6000).",
    )
    parser.add_argument(
        "--min-pair-frequency",
        type=int,
        default=2,
        help="Stop if the best pair occurs fewer than this many times.",
    )
    parser.add_argument(
        "--line-limit",
        type=int,
        default=None,
        help="Optional number of lines to read from the corpus.",
    )
    parser.add_argument(
        "--merges-out",
        type=Path,
        default=Path("merges.txt"),
        help="Output path for learned merges.",
    )
    parser.add_argument(
        "--vocab-out",
        type=Path,
        default=Path("vocab.json"),
        help="Output path for vocabulary JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    vocab = read_corpus_words(args.input, limit=args.line_limit)

    target = max(args.target_size, len(collect_initial_symbols(vocab)) + 1)
    merges, symbols = train_bpe(
        vocab,
        target_vocab_size=target,
        min_pair_frequency=max(1, args.min_pair_frequency),
    )

    write_merges(args.merges_out, merges)
    write_vocab(args.vocab_out, symbols)

    print(f"Wrote merges to {args.merges_out}")
    print(f"Wrote vocab  to {args.vocab_out}")


if __name__ == "__main__":
    main()

