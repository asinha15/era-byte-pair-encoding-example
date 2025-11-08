# Hindi BPE Tokenizer

Custom Byte Pair Encoding (BPE) tokenizer for Hindi text with a 7k-token vocabulary and a ≥3.2 compression ratio. The project includes tooling to build the corpus, train merges, export Hugging Face–compatible assets, and validate compression.

## Project Layout
- `scripts/prepare_corpus.py` – synthesizes a Hindi corpus and train/validation splits.
- `scripts/bpe_trainer.py` – trains the BPE merges/vocabulary.
- `scripts/bpe_tokenizer.py` – encode/decode utilities for the trained tokenizer.
- `scripts/evaluate_compression.py` – computes compression ratios.
- `scripts/export_hf_tokenizer.py` – serializes artifacts for Hugging Face Hub.
- `tests/` – example-based smoke tests that print token IDs/strings.
- `notebooks/hf_tokenizer_demo.ipynb` – Hub-based usage walkthrough.
- `docs/` – pipeline walkthrough and Hugging Face deployment guide.

## Quick Start
```bash
git clone https://github.com/<your-account>/hindi-bpe.git
cd hindi-bpe

# Set up environment
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt  # if you maintain one
```

## Build the Tokenizer
1. Generate corpus and splits:
   ```bash
   python3 scripts/prepare_corpus.py
   ```
2. Train BPE merges/vocab (results saved to `artifacts/`):
   ```bash
   python3 scripts/bpe_trainer.py \
     --input data/hindi_train.txt \
     --target-size 7000 \
     --min-pair-frequency 1 \
     --merges-out artifacts/merges.txt \
     --vocab-out artifacts/vocab.json
   ```
3. Evaluate compression (should report ~3.6 ratio):
   ```bash
   python3 scripts/evaluate_compression.py
   ```

## Hugging Face Exports
```bash
uv pip install tokenizers transformers huggingface_hub
python3 scripts/export_hf_tokenizer.py
```
The command generates `tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json` in `hf_tokenizer/`. Upload them (plus notebook/README) to a Hugging Face repo following `docs/huggingface_guide.md`.

## Tests
Run the example-smoke tests:
```bash
pytest tests/test_tokenizer_examples.py
```
Pytest is configured with `-s -vv`, so token IDs and decoded strings print to the console.

## Notebook Demo
Open `notebooks/hf_tokenizer_demo.ipynb` locally or in Colab. Update `repo_id` to your Hugging Face repo and run through the cells to see Hub-based tokenization examples.

## Notes
- The repository ignores `build/` and `hf_tokenizer/*.json` outputs; regenerate them via the scripts as needed.
- Be sure only one instance of the tokenizer training pipeline runs at a time to avoid overwriting artifacts mid-run.

