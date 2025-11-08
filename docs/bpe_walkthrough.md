# Hindi BPE Tokenizer Walkthrough

## Dataset Preparation
- Generated a synthetic-yet-natural Hindi corpus by combining curated paragraphs, templated news-style sentences, and 18k procedurally constructed Hindi words.
- Script: `scripts/prepare_corpus.py`
  - Outputs: `data/hindi_corpus.txt`, `data/hindi_train.txt` (90%), `data/hindi_valid.txt` (10%).
  - Normalizes whitespace so downstream training works with clean text.

## Training the Tokenizer
- Trainer: `scripts/bpe_trainer.py`
  - Implements the classic subword BPE algorithm over word spellings (with the `</w>` word boundary marker).
  - Target vocabulary size: 7,000 tokens; specials (`<pad>`, `<unk>`, space, newline, tab) appended automatically.
  - CLI example:

```
python3 scripts/bpe_trainer.py \
  --input data/hindi_train.txt \
  --target-size 7000 \
  --min-pair-frequency 1 \
  --merges-out artifacts/merges.txt \
  --vocab-out artifacts/vocab.json
```

- Resulting assets live under `artifacts/`.

## Encoding & Decoding
- Utility: `scripts/bpe_tokenizer.py`
  - Class `BPETokenizer` loads merges/vocab, provides `encode` and `decode`.
  - Preserves whitespace by emitting dedicated tokens for space, tab, newline.
  - Quick demo (also runs when executing the module directly):

```
python3 scripts/bpe_tokenizer.py
```

```
Encoded IDs: [...]
Restored text matches: True
```

### Programmatic Use

```python
from pathlib import Path
from bpe_tokenizer import BPETokenizer

tokenizer = BPETokenizer.from_files(
    merges_path=Path("artifacts/merges.txt"),
    vocab_path=Path("artifacts/vocab.json"),
)

sample = "वाराणसी की सुबह अद्भुत होती है।"
ids = tokenizer.encode(sample)
restored = tokenizer.decode(ids)
assert restored == sample
```

## Compression Evaluation
- Script: `scripts/evaluate_compression.py`
  - Measures compression on `data/hindi_valid.txt` using the bit-width implied by the vocabulary.
  - Run:

```
python3 scripts/evaluate_compression.py
```

- Observed metrics:
  - Original bytes: `612,513`
  - Encoded bytes: `168,411`
  - Token count: `103,637`
  - **Compression ratio:** `3.637` (≥ 3.2 requirement met)

## Project Structure
- `data/` – corpus and train/validation splits
- `scripts/prepare_corpus.py` – corpus generation
- `scripts/bpe_trainer.py` – learns merges + vocabulary
- `scripts/bpe_tokenizer.py` – encode/decode helper
- `scripts/evaluate_compression.py` – compression stats
- `artifacts/` – model outputs (`merges.txt`, `vocab.json`)

## Next Steps
- Experiment with different corpora or raising the vocab target to improve coverage.
- Add streaming encode utilities for large files.
- Evaluate downstream impacts (e.g., language modeling perplexity) with this tokenizer.

## Environment Setup
- Create and activate a virtualenv with `uv` (installed via Homebrew in this workspace):

```
uv venv .venv
source .venv/bin/activate
```

- Install project tooling (e.g., pytest) inside the environment:

```
uv pip install pytest
```

- Deactivate when finished:

```
deactivate
```

