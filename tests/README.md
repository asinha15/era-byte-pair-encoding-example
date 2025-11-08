# Tokenizer Example Tests

## Prerequisites
- Ensure `artifacts/merges.txt` and `artifacts/vocab.json` exist (run `scripts/bpe_trainer.py` if needed).
- Python dependencies are only from the standard library.

## Running the Examples
From the repository root:

```
python3 -m pytest tests/test_tokenizer_examples.py
```

Pytest is configured (via `pytest.ini`) to run with `-s -vv`, so you'll see verbose case names along with the printed token IDs and decoded strings.

To inspect a single example quickly:

```
python3 -m pytest tests/test_tokenizer_examples.py::test_basic_sentence -s
```

The `-s` flag keeps the helper prints visible so you can copy/paste the token IDs or decoded text.

