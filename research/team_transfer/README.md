# Capability-Conditioned Decoder-Reliance Diagnostic

This package tests whether variable-team coordination is present in policy
outputs or supplied by a structured matching decoder. The primary benchmark
removes explicit task-type one-hot features and evaluates:

- generic Set Transformer attention;
- PMA latent-query baselines with 2, 4, or 8 queries selected on validation;
- a parameter-matched transport-normalized Set Transformer;
- independent, external Sinkhorn, and Hungarian decoding;
- shuffled and noisy capability interventions;
- IID, size, capability, task-composition, dropout, and joint shifts.

The benchmark is supervised and synthetic. It does not establish sequential
MARL, language grounding, or football performance.

## Reproduce

```bash
python3 -m pytest -o addopts='' -p no:rerunfailures \
  research/team_transfer/test_benchmark.py -q

python3 -m research.team_transfer.run_experiments \
  --device cpu \
  --no-task-one-hot \
  --methods set_transformer pma_2 pma_4 pma_8 transport_set \
  --seeds 11 23 37 41 53 \
  --output research/team_transfer/results/raw_results_v5_auditable_noonehot.json

python3 -m research.team_transfer.analyze_v2
```

Stored raw JSON is the source of every generated table, macro, and figure.
The retained V5 paper artifact is a same-code local CPU fallback because the
completed Vessl run's ephemeral endpoint closed before result retrieval.
