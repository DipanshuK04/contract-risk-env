"""Download and parse CUAD v1."""

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from clausegym.categories import Category
from clausegym.models import Contract, Span

CUAD_URL = "https://github.com/TheAtticusProject/cuad/raw/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/data.zip"
CUAD_SHA256 = "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a"
CUAD_MEMBER = "CUADv1.json"


def download(data_dir: Path) -> Path:
    """Fetch the pinned CUAD archive, verify its checksum and extract the JSON."""
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / CUAD_MEMBER
    if target.exists():
        return target
    archive = data_dir / "cuad.zip"
    urllib.request.urlretrieve(CUAD_URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != CUAD_SHA256:
        archive.unlink()
        raise RuntimeError(f"checksum mismatch for {CUAD_URL}: got {digest}")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extract(CUAD_MEMBER, data_dir)
    archive.unlink()
    return target


def parse(raw: dict[str, Any]) -> list[Contract]:
    """Turn CUAD's SQuAD-style JSON into Contract records.

    Raises if a contract lacks a question for a scored category, because treating
    "not annotated" as "absent" would silently create wrong labels.
    """
    wanted = {c.value: c for c in Category}
    contracts = []
    for entry in raw["data"]:
        title = entry["title"]
        (paragraph,) = entry["paragraphs"]
        text = paragraph["context"]
        clauses: dict[Category, tuple[Span, ...]] = {}
        for qa in paragraph["qas"]:
            category = wanted.get(qa["id"].rsplit("__", 1)[-1])
            if category is None:
                continue
            spans = {
                (a["answer_start"], a["answer_start"] + len(a["text"]), a["text"])
                for a in qa["answers"]
            }
            clauses[category] = tuple(
                Span(start=s, end=e, text=t) for s, e, t in sorted(spans)
            )
        unannotated = set(Category) - set(clauses)
        if unannotated:
            raise ValueError(f"{title}: no annotation for {sorted(c.value for c in unannotated)}")
        contracts.append(Contract(contract_id=title, text=text, clauses=clauses))
    ids = [c.contract_id for c in contracts]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate contract ids in CUAD file")
    return contracts


def load(path: Path) -> list[Contract]:
    with path.open(encoding="utf-8") as handle:
        return parse(json.load(handle))
