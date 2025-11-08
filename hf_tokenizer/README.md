# Hugging Face Tokenizer Assets

This directory provides serializer output that aligns with Hugging Face's tokenizer format. Files are produced by running `scripts/export_hf_tokenizer.py`.

Generated artifacts:
- `tokenizer.json` – serialized merges/vocab in [Tokenizer](https://huggingface.co/docs/tokenizers/python/latest/api/tokenizer) JSON format
- `tokenizer_config.json` – minimal metadata containing special tokens

These files can be uploaded directly to a Hugging Face Hub repository to enable `AutoTokenizer.from_pretrained`. See `docs/huggingface_guide.md` for more detail.

