from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.base.read_text(encoding="utf-8"))
    extra = json.loads(args.extra.read_text(encoding="utf-8"))
    methods = list(base["methods"])
    for method in extra["methods"]:
        if method not in methods:
            methods.append(method)
    keys = {(row["seed"], row["method"]) for row in extra["results"]}
    rows = [row for row in base["results"] if (row["seed"], row["method"]) not in keys]
    rows.extend(extra["results"])
    base["methods"] = methods
    base["results"] = sorted(rows, key=lambda row: (row["seed"], methods.index(row["method"])))
    base["capacity_matched_extension"] = {
        "source": str(args.extra),
        "methods": extra["methods"],
        "candidate_configs": extra["candidate_configs"],
    }
    args.output.write_text(json.dumps(base, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
