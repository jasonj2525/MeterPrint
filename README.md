# MeterPrint Open Science Artifact

Paper: [MeterPrint: Black-Box LLM Identification via Token-Usage Side Channels](https://arxiv.org/pdf/2612.06667).

This artifact contains the core MeterPrint code and anonymized data released
with the paper. The default workflow reproduces the classifier and ablation
results offline without contacting any commercial API.

## Quick Start

Use Python 3.9 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash reproduce.sh
```

The final verifier should report:

```text
reference: 55/56 (98.2%)
held-out:  26/27 (96.3%)
verification passed: classifier and ablations match the paper
```

Fresh outputs are written under `reproduced/`. The complete offline run normally
takes less than one minute on a laptop and does not require a GPU.

## Artifact Layout

- `reproduce.sh`: One-command offline reproduction and verification.
- `MeterPrint/`: LLM version inference pipeline.
- `fingerprint_lab/`: Evidence collection and fingerprint-database construction.
- `classifier/`: Feature extraction and classifier training.
- `data/`: Endpoint evidence snapshots, trained classifier.
- `tools/`: Verifier comparing `reproduced/` against the paper numbers.
- `tokenizer_exp/`: Controlled tokenizer study (see `tokenizer_exp/README.md`).

## Clarification

Suppliers discussed as anomalous are represented by stable `supplier-xxxx`
aliases, where `xxxx` is the first four hexadecimal characters of a keyed
HMAC-SHA3-256 digest of the supplier name. The secret and private
alias mapping are not included.
