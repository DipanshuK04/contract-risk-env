# ClauseGym

A reinforcement learning environment for contract review on real contracts, where
every finding must be backed by evidence and all grading is done by code.

**Status:** Week 1 of 8 (data foundation). The environment is not built yet.


## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
clausegym download               # pinned CUAD v1, checksum verified
clausegym split                  # writes data/splits.json
clausegym stats
pytest
```

## What is here

| Module | Job |
| --- | --- |
| `categories.py` | The 10 CUAD clause types that are scored |
| `models.py` | Typed contracts and evidence spans, validated against the text |
| `cuad.py` | Pinned download and strict parsing |
| `splits.py` | Leak-free train, validation and test splits |

## Why the splits are grouped

Some companies filed several agreements in CUAD. A random split would place related
contracts in both train and test. Contracts that share a filer name, or most of their
text (Jaccard similarity of sampled word 8-grams of at least 0.5), are kept together.
On the 510 contracts this gives 456 groups and a 356 / 77 / 77 split.

Limit: grouping cannot see a template shared by different companies below that
similarity threshold.

## Data

[CUAD v1](https://zenodo.org/records/4595826) by The Atticus Project, CC BY 4.0.
The data is downloaded, not redistributed here. A clause counts as "absent" when
CUAD's annotators marked no text for it.
