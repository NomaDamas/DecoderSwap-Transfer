from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path


METHODS = (
    "set_transformer",
    "pma_2",
    "pma_4",
    "pma_8",
    "transport_set",
)
SEEDS = (11, 23, 37, 41, 53)


def load_shard(
    path: Path,
    *,
    expected_seed: int | None = None,
    expected_method: str | None = None,
) -> dict:
    payload = json.loads(path.read_text())
    rows = payload.get("results")
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError(f"shard must contain exactly one result: {path}")
    row = rows[0]
    seed = row.get("seed")
    method = row.get("method")
    if expected_seed is not None and seed != expected_seed:
        raise ValueError(
            f"shard seed mismatch: path={path} expected={expected_seed} actual={seed}"
        )
    if expected_method is not None and method != expected_method:
        raise ValueError(
            f"shard method mismatch: path={path} "
            f"expected={expected_method} actual={method}"
        )
    if payload.get("seeds") != [seed] or payload.get("methods") != [method]:
        raise ValueError(f"shard metadata does not match its result row: {path}")
    if payload.get("benchmark_variant", {}).get("include_task_type_one_hot") is not False:
        raise ValueError(f"shard is not the no-task-one-hot benchmark: {path}")
    return payload


def merge_results(
    shards: list[Path],
    output: Path,
    *,
    execution_label: str = "unspecified-sharded-run",
) -> None:
    payloads = [load_shard(path) for path in shards]
    first = payloads[0]
    source_devices = sorted(
        {str(payload.get("device", "unknown")) for payload in payloads}
    )
    merged = {
        "device": source_devices[0] if len(source_devices) == 1 else "mixed",
        "execution_provenance": {
            "label": execution_label,
            "source_devices": source_devices,
            "shard_count": len(payloads),
        },
        "methods": list(METHODS),
        "splits": first["splits"],
        "seeds": list(SEEDS),
        "benchmark_variant": first["benchmark_variant"],
        "candidate_configs": {},
        "results": [],
        "shards": [str(path) for path in shards],
    }
    for payload in payloads:
        merged["candidate_configs"].update(payload["candidate_configs"])
        merged["results"].extend(payload["results"])
    merged["results"].sort(key=lambda row: (row["seed"], METHODS.index(row["method"])))
    expected = {(seed, method) for seed in SEEDS for method in METHODS}
    observed = {(row["seed"], row["method"]) for row in merged["results"]}
    if observed != expected or len(merged["results"]) != len(expected):
        raise RuntimeError(
            f"incomplete shard merge: missing={sorted(expected - observed)} "
            f"unexpected={sorted(observed - expected)} "
            f"rows={len(merged['results'])} expected_rows={len(expected)}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--workers-per-gpu", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--execution-label",
        default="unspecified-sharded-run",
        help="Human-readable provenance label stored in the merged JSON.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.output_dir / "shards"
    log_dir = args.output_dir / "logs"
    shard_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    pending = deque()
    completed: list[Path] = []
    for seed in SEEDS:
        for method in METHODS:
            shard = shard_dir / f"seed_{seed}_{method}.json"
            if shard.exists():
                try:
                    load_shard(
                        shard,
                        expected_seed=seed,
                        expected_method=method,
                    )
                except (OSError, json.JSONDecodeError, ValueError) as error:
                    print(f"rerunning invalid shard {shard}: {error}", flush=True)
                    pending.append((seed, method))
                else:
                    completed.append(shard)
            else:
                pending.append((seed, method))
    available = deque(
        gpu
        for gpu in range(args.gpus)
        for _ in range(args.workers_per_gpu)
    )
    active: dict[subprocess.Popen, tuple[int, int, str, object, Path]] = {}
    while pending or active:
        while pending and available:
            gpu = available.popleft()
            seed, method = pending.popleft()
            shard = shard_dir / f"seed_{seed}_{method}.json"
            log_path = log_dir / f"seed_{seed}_{method}.log"
            log_handle = log_path.open("w", encoding="utf-8")
            env = os.environ.copy()
            if args.device.startswith("cuda"):
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            command = [
                sys.executable,
                "-m",
                "research.team_transfer.run_experiments",
                "--device",
                args.device,
                "--no-task-one-hot",
                "--methods",
                method,
                "--seeds",
                str(seed),
                "--output",
                str(shard),
            ]
            process = subprocess.Popen(
                command,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            active[process] = (gpu, seed, method, log_handle, shard)

        finished = []
        for process, task in active.items():
            return_code = process.poll()
            if return_code is None:
                continue
            gpu, seed, method, log_handle, shard = task
            log_handle.close()
            available.append(gpu)
            if return_code != 0 or not shard.exists():
                raise RuntimeError(
                    f"shard failed: seed={seed} method={method} "
                    f"return_code={return_code}"
                )
            completed.append(shard)
            finished.append(process)
        for process in finished:
            del active[process]
        if active and not finished:
            time.sleep(1.0)

    merge_results(
        completed,
        args.output_dir / "raw_results_v5_auditable_noonehot.json",
        execution_label=args.execution_label,
    )
    (args.output_dir / "status.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "shards": len(completed),
                "gpus": args.gpus,
                "workers_per_gpu": args.workers_per_gpu,
                "device": args.device,
                "execution_label": args.execution_label,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
