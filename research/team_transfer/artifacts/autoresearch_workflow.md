# Autoresearch Workflow

## Current Loop

1. Convert a broad transfer claim into a falsifiable representation question.
2. Search prior art and narrow novelty before selecting the architecture claim.
3. Build a baseline portfolio that targets the likely shortcut:
   generic set attention, PMA query-count sweep, and structured decoders.
4. Give each trainable method the same three-candidate budget.
5. Select configurations using held-out IID validation only.
6. Freeze selection and evaluate seven fixed splits over five paired seeds.
7. Run decoder swaps, task-type shortcut removal, capability interventions,
   permutation tests, and collision checks.
8. Generate paper artifacts only from stored raw JSON.
9. Red-team the claim; downgrade or reject it when controls do not support it.
10. Record failed hypotheses and corrected bugs rather than deleting them.

## Evolution of the Hypothesis

The initial `PrimitiveSet` hypothesis failed novelty review. Its four latent
queries matched the four benchmark task types, PMA was missing, the
zero-capability ablation made agents exchangeable, and independent decoding
confounded representation with matching. The paper no longer claims that
latent queries are novel or that this ablation proves causal necessity.

The corrected hypothesis is narrower:

> A capability-conditioned transport bottleneck can reduce reliance on an
> external matching decoder under controlled composition shifts.

The new protocol adds PMA-2/4/8 with validation selection, parameter-matched
Set Transformer and transport models, task-type one-hot removal, independent /
external Sinkhorn / Hungarian decoder swaps, and shuffled/noisy capability
interventions scored against the unperturbed ground truth.

## Corrected Failures

- A variable-task idle-label indexing bug invalidated the first smoke run.
  Affected outputs were discarded and all reported runs restarted.
- The first intervention evaluator scored perturbed capabilities as if they
  were ground truth. It now predicts from perturbed observations but computes
  utility against the original agents and oracle.
- The earlier all-zero capability test remains historical evidence only; it is
  not used as a causal ablation.

## Stop Conditions

The transport claim must be downgraded if independent utility collapses, PMA
selection removes the advantage, task-type one-hot removal removes the effect,
or capability interventions reveal no dependence on capability mapping.
Sequential MARL and football claims remain blocked until tested directly.
