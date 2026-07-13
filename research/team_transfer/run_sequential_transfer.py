from __future__ import annotations

import argparse
import json
from pathlib import Path

from .sequential_benchmark import (
    DEFAULT_SEEDS,
    SET_TRANSFER_METHODS,
    SourcePretrainConfig,
    SequentialTrainConfig,
    TRANSPORT_TRANSFER_METHODS,
    auto_device,
    quick_sequential_config,
    quick_source_config,
    run_single_seed,
    split_signature,
    summarize_results,
)


METHODS = (
    *TRANSPORT_TRANSFER_METHODS,
    *SET_TRANSFER_METHODS,
    "scratch",
    "capability_ablated",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/team_transfer/results/sequential_transfer_results.json"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    device = auto_device(args.device)
    source_config: SourcePretrainConfig
    sequential_config: SequentialTrainConfig
    if args.quick:
        source_config = quick_source_config()
        sequential_config = quick_sequential_config()
    else:
        source_config = SourcePretrainConfig()
        sequential_config = SequentialTrainConfig()

    rows = []
    for seed in args.seeds:
        rows.extend(
            run_single_seed(
                seed=seed,
                methods=args.methods,
                device=device,
                source_config=source_config,
                sequential_config=sequential_config,
            )
        )

    payload = {
        "device": str(device),
        "methods": list(args.methods),
        "output_schema_version": "sequential_transfer_v1",
        "quick": bool(args.quick),
        "seeds": list(args.seeds),
        "source_config": vars(source_config),
        "sequential_config": vars(sequential_config),
        "split_signature": split_signature(),
        "results": rows,
        "summary": summarize_results(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
