# Reproducibility Report

## Environment

- Local verification: Python 3.10, CPU.
- Vessl verification: Python 3.13.9, PyTorch 2.9.1+cu130, SciPy 1.18.0.
- Accelerator: four NVIDIA A100-SXM4 80GB GPUs.
- Primary seeds: 11, 23, 37, 41, 53.

## Execution

`research/team_transfer/run_vessl_parallel.py` queues every seed/method pair,
uses at most two workers per GPU, stores one raw JSON and log per shard, verifies
the complete 25-pair Cartesian product, and merges the result. Each shard stores
all three candidate validation metrics, the selected config, fixed test metrics,
three decoders, capability input corruption, relabeled counterfactuals,
permutation error, and parameter count.

## Verification

```bash
python3 -m pytest -o addopts='' -p no:rerunfailures \
  research/team_transfer/test_benchmark.py -q
python3 -m py_compile research/team_transfer/*.py
python3 -m research.team_transfer.analyze_v2
```

All paper tables, macros, and figures are generated from raw JSON. Model weights
are not stored or committed because evaluation occurs immediately after each
deterministic training run.

The canonical generated paper inputs are under `paper/tables/` and
`paper/figures/`. Same-named files at the `paper/` root are historical outputs
and are not included by `main.tex`.

## Known Limits

CUDA kernels may not be bitwise deterministic across hardware. The protocol
fixes Python, NumPy, and PyTorch seeds, but reports seed-level distributions
rather than requiring byte-identical weights.

The Vessl run reached `25/25` completed shards and produced a merged JSON on the
remote filesystem. The ephemeral SSH endpoint closed before the tarball could
be retrieved. The repository therefore retains a same-code, same-seed local CPU
rerun as the paper's traceable raw artifact; the Vessl completion evidence is
reported as execution evidence, not substituted for unavailable raw numbers.
The retained raw JSON records `execution_provenance.label =
local-cpu-fallback`; it must not be described as retrieved Vessl output.
