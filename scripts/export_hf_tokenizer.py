"""
Export trained BPE merges/vocab into Hugging Face tokenizer JSON files.
"""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace


def load_merges(path: Path) -> list[tuple[str, str]]:
    merges: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"Invalid merge rule: {line}")
            merges.append((parts[0], parts[1]))
    return merges


def load_vocab(path: Path) -> dict[str, int]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def export_to_hf(
    vocab_path: Path,
    merges_path: Path,
    output_dir: Path,
) -> None:
    vocab = load_vocab(vocab_path)
    merges = load_merges(merges_path)

    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(BPE(vocab=vocab, merges=merges, end_of_word_suffix="</w>"))
    tokenizer.pre_tokenizer = Whitespace()

    tokenizer_json_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_json_path))

    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_type": "hf_bpe",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "padding_side": "right",
        "truncation_side": "right",
        "model_max_length": 512,
        "special_tokens_map_file": "special_tokens_map.json",
    }

    config_path = output_dir / "tokenizer_config.json"
    config_path.write_text(
        json.dumps(tokenizer_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    special_tokens_map = {
        "unk_token": "<unk>",
        "pad_token": "<pad>",
    }
    special_tokens_map_path = output_dir / "special_tokens_map.json"
    special_tokens_map_path.write_text(
        json.dumps(special_tokens_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote Hugging Face tokenizer JSON to {tokenizer_json_path}")
    print(f"Wrote tokenizer config to {config_path}")
    print(f"Wrote special tokens map to {special_tokens_map_path}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    vocab_path = project_root / "artifacts" / "vocab.json"
    merges_path = project_root / "artifacts" / "merges.txt"
    output_dir = project_root / "hf_tokenizer"

    export_to_hf(vocab_path, merges_path, output_dir)


if __name__ == "__main__":
    main()

