"""Command line entry point: download, split, stats."""

import argparse
import json
from pathlib import Path

from clausegym import cuad
from clausegym.categories import Category
from clausegym.splits import SPLITS, make_splits


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="clausegym")
    parser.add_argument("command", choices=["download", "split", "stats"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)

    if args.command == "download":
        print(cuad.download(args.data_dir))
        return

    contracts = cuad.load(args.data_dir / cuad.CUAD_MEMBER)
    manifest = args.data_dir / "splits.json"

    if args.command == "split":
        splits = make_splits(contracts, seed=args.seed)
        manifest.write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8")
        print({name: len(ids) for name, ids in splits.items()})
        return

    splits = json.loads(manifest.read_text(encoding="utf-8"))
    by_id = {c.contract_id: c for c in contracts}
    print(f"{'clause present in':36}" + "".join(f"{s:>12}" for s in SPLITS))
    print(f"{'(contracts)':36}" + "".join(f"{len(splits[s]):>12}" for s in SPLITS))
    for category in Category:
        cells = ""
        for name in SPLITS:
            present = sum(bool(by_id[i].clauses[category]) for i in splits[name])
            cells += f"{present / len(splits[name]):>12.0%}"
        print(f"{category.value:36}{cells}")


if __name__ == "__main__":
    main()
