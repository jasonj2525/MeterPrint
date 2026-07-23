# Tokenizer Language Fingerprint Experiment

Controlled experiment relating a BPE tokenizer's training-corpus language
mixture to the zh/en language fingerprint it produces.

Pipeline:

1. Sample training corpora at 61 log-spaced zh:en character ratios from
   `1:100` to `100:1` (30M Unicode characters each).
2. Train two 32k tokenizers per ratio: SentencePiece BPE and ByteLevel BPE.
3. Compute `zh_tokens / en_tokens` on the paired probe in
   `data/probes/language/simple_en_zh_prompt_pair_1.jsonl`.
4. Emit a language-fingerprint summary per run.

## Install

```bash
cd tokenizer_exp
python3 -m pip install -r requirements.txt
```

## Inputs

Download zh/en Wikipedia training text from HuggingFace:

```bash
python3 scripts/download_data.py --force
```

## Run

End-to-end:

```bash
python3 scripts/run_all.py \
  --zh-source data/raw/wikipedia_zh.txt \
  --en-source data/raw/wikipedia_en.txt
```
