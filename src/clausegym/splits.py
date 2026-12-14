"""Leak-free train/validation/test splits.

A random split by contract would put two agreements from the same company, often
built on the same template, on both sides. Contracts are therefore first merged
into groups (same filer, or heavily overlapping text) and whole groups are split.
"""

import hashlib
import re
from collections.abc import Sequence
from itertools import combinations

from clausegym.models import Contract

SPLITS = ("train", "validation", "test")
DEFAULT_RATIOS = (0.70, 0.15, 0.15)
SHINGLE_WORDS = 8
SAMPLE_MODULUS = 16
SIMILARITY_THRESHOLD = 0.5


def filer_key(contract_id: str) -> str:
    """Company prefix of a CUAD filename, ignoring case and punctuation."""
    return re.sub(r"[^a-z0-9]", "", contract_id.split("_", 1)[0].lower())


def fingerprint(text: str) -> frozenset[int]:
    """A stable 1-in-16 sample of the hashed word 8-grams of a text."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    sample = set()
    for i in range(max(len(words) - SHINGLE_WORDS + 1, 1)):
        shingle = " ".join(words[i : i + SHINGLE_WORDS]).encode()
        value = int.from_bytes(hashlib.blake2b(shingle, digest_size=8).digest(), "big")
        if value % SAMPLE_MODULUS == 0:
            sample.add(value)
    return frozenset(sample)


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def group_contracts(contracts: Sequence[Contract]) -> list[list[str]]:
    """Union-find over contracts that share a filer or most of their text."""
    parent = {c.contract_id: c.contract_id for c in contracts}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    first_by_filer: dict[str, str] = {}
    for c in contracts:
        union(c.contract_id, first_by_filer.setdefault(filer_key(c.contract_id), c.contract_id))

    prints = {c.contract_id: fingerprint(c.text) for c in contracts}
    for a, b in combinations(prints, 2):
        if jaccard(prints[a], prints[b]) >= SIMILARITY_THRESHOLD:
            union(a, b)

    groups: dict[str, list[str]] = {}
    for c in contracts:
        groups.setdefault(find(c.contract_id), []).append(c.contract_id)
    return sorted(sorted(members) for members in groups.values())


def make_splits(
    contracts: Sequence[Contract],
    seed: int = 13,
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
) -> dict[str, list[str]]:
    """Assign whole groups to splits, deterministically for a given seed."""
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1")
    groups = group_contracts(contracts)
    groups.sort(key=lambda g: hashlib.sha256(f"{seed}:{g[0]}".encode()).hexdigest())

    targets = dict(zip(SPLITS, (r * len(contracts) for r in ratios), strict=True))
    result: dict[str, list[str]] = {name: [] for name in SPLITS}
    for group in groups:
        # The split that is furthest below its target, relative to its size.
        name = max(SPLITS, key=lambda s: (targets[s] - len(result[s])) / targets[s])
        result[name].extend(group)
    return {name: sorted(ids) for name, ids in result.items()}
