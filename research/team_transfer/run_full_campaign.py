from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path


STATIC_METHODS = (
    "fixed_id",
    "independent",
    "mean_pool",
    "capability_hypernet",
    "set_transformer",
    "set_transformer_capacity",
    "primitive_set",
    "primitive_no_capability",
    "pma_2",
    "pma_4",
    "pma_8",
    "transport_set",
)
SEQUENTIAL_METHODS = (
    "transfer_frozen",
    "transfer_finetune",
    "transfer_shuffled",
    "set_transfer_frozen",
    "set_transfer_finetune",
    "set_transfer_shuffled",
    "scratch",
    "capability_ablated",
)
DEFAULT_SEEDS = (11, 23, 37, 41, 53)


@dataclass(frozen=True)
class Task:
    environment: str
    method: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.environment}_seed_{self.seed}_{self.method}"


def task_output(root: Path, task: Task) -> Path:
    return root / "shards" / task.environment / f"{task.name}.json"


def valid_task_output(path: Path, task: Task) -> bool:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        payload.get("campaign_task") == asdict(task)
        and payload.get("status") == "completed"
        and isinstance(payload.get("results"), dict)
    )


def command_for(task: Task, output: Path, device: str) -> list[str]:
    if task.environment == "static":
        raw_output = output.with_suffix(".raw.json")
        return [
            sys.executable,
            "-m",
            "research.team_transfer.run_experiments",
            "--device",
            device,
            "--no-task-one-hot",
            "--methods",
            task.method,
            "--seeds",
            str(task.seed),
            "--output",
            str(raw_output),
        ]
    return [
        sys.executable,
        "-m",
        "research.team_transfer.run_sequential_transfer",
        "--device",
        device,
        "--methods",
        task.method,
        "--seeds",
        str(task.seed),
        "--output",
        str(output.with_suffix(".raw.json")),
    ]


def finalize_task_output(output: Path, task: Task) -> None:
    raw_output = output.with_suffix(".raw.json")
    payload = json.loads(raw_output.read_text())
    output.write_text(
        json.dumps(
            {
                "status": "completed",
                "campaign_task": asdict(task),
                "results": payload,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def write_status(
    root: Path,
    *,
    state: str,
    completed: list[Task],
    pending: deque[Task],
    active: dict[subprocess.Popen, tuple[int, Task, object, Path]],
    failures: list[dict],
) -> None:
    payload = {
        "status": state,
        "updated_at_unix": time.time(),
        "completed": len(completed),
        "pending": len(pending),
        "active": [
            {"gpu": gpu, **asdict(task)}
            for gpu, task, _, _ in active.values()
        ],
        "failures": failures,
    }
    (root / "status.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def make_bundle(root: Path) -> tuple[Path, str]:
    bundle = root.with_suffix(".tar.gz")
    with tarfile.open(bundle, "w:gz") as archive:
        archive.add(root, arcname=root.name)
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    bundle.with_suffix(bundle.suffix + ".sha256").write_text(
        f"{digest}  {bundle.name}\n",
        encoding="utf-8",
    )
    return bundle, digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--workers-per-gpu", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--static-methods",
        nargs="+",
        default=list(STATIC_METHODS),
    )
    parser.add_argument(
        "--sequential-methods",
        nargs="+",
        default=list(SEQUENTIAL_METHODS),
    )
    parser.add_argument("--skip-static", action="store_true")
    parser.add_argument("--skip-sequential", action="store_true")
    args = parser.parse_args()
    if args.skip_static and args.skip_sequential:
        parser.error("cannot skip both static and sequential environments")

    root = args.output_dir
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "shards" / "static").mkdir(parents=True, exist_ok=True)
    (root / "shards" / "sequential").mkdir(parents=True, exist_ok=True)
    environment_methods = []
    if not args.skip_sequential:
        environment_methods.append(("sequential", args.sequential_methods))
    if not args.skip_static:
        environment_methods.append(("static", args.static_methods))
    tasks = [
        Task(environment, method, seed)
        for seed in args.seeds
        for environment, methods in environment_methods
        for method in methods
    ]
    pending: deque[Task] = deque()
    completed: list[Task] = []
    for task in tasks:
        output = task_output(root, task)
        if output.exists() and valid_task_output(output, task):
            completed.append(task)
        else:
            pending.append(task)

    available = deque(
        gpu
        for gpu in range(args.gpus)
        for _ in range(args.workers_per_gpu)
    )
    active: dict[subprocess.Popen, tuple[int, Task, object, Path]] = {}
    failures: list[dict] = []
    write_status(
        root,
        state="running",
        completed=completed,
        pending=pending,
        active=active,
        failures=failures,
    )
    while pending or active:
        while pending and available:
            gpu = available.popleft()
            task = pending.popleft()
            output = task_output(root, task)
            log_path = root / "logs" / f"{task.name}.log"
            log_handle = log_path.open("w", encoding="utf-8")
            env = os.environ.copy()
            if args.device.startswith("cuda"):
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            process = subprocess.Popen(
                command_for(task, output, args.device),
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            active[process] = (gpu, task, log_handle, output)

        finished = []
        for process, (gpu, task, log_handle, output) in active.items():
            return_code = process.poll()
            if return_code is None:
                continue
            log_handle.close()
            available.append(gpu)
            if return_code == 0:
                try:
                    finalize_task_output(output, task)
                except (OSError, json.JSONDecodeError, KeyError) as error:
                    return_code = 1
                    failures.append(
                        {
                            **asdict(task),
                            "error": f"output finalization: {error}",
                        }
                    )
            if return_code == 0 and valid_task_output(output, task):
                completed.append(task)
            else:
                failures.append(
                    {
                        **asdict(task),
                        "return_code": return_code,
                        "log": str(root / "logs" / f"{task.name}.log"),
                    }
                )
            finished.append(process)
        for process in finished:
            del active[process]
        write_status(
            root,
            state="running",
            completed=completed,
            pending=pending,
            active=active,
            failures=failures,
        )
        if active and not finished:
            time.sleep(1.0)

    state = "completed" if not failures and len(completed) == len(tasks) else "failed"
    write_status(
        root,
        state=state,
        completed=completed,
        pending=pending,
        active=active,
        failures=failures,
    )
    manifest = {
        "status": state,
        "tasks": [asdict(task) for task in tasks],
        "completed_tasks": [asdict(task) for task in completed],
        "failures": failures,
        "gpus": args.gpus,
        "workers_per_gpu": args.workers_per_gpu,
        "device": args.device,
    }
    (root / "campaign_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    bundle, digest = make_bundle(root)
    print(
        json.dumps(
            {
                "status": state,
                "bundle": str(bundle),
                "sha256": digest,
                "completed": len(completed),
                "expected": len(tasks),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if state != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
