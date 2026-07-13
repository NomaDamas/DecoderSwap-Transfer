# Reviewer 1: Soundness

## Scores

- Soundness: 3/4
- Presentation: 3/4
- Significance: 2/4
- Originality: 2/4
- Overall: 4/6
- Confidence: 4/5

## Review

The decoder-swap protocol, no-onehot condition, PMA query sweep, fixed seeds,
and auditable validation selection address several serious flaws in the initial
PrimitiveSet study. The transport policy's independent-decoder advantage is
credible within the benchmark. The main limitation is structural: the oracle
and metric are one-to-one assignment, and the proposed bottleneck directly
encodes that constraint. The paper correctly avoids claiming encoder-only
causality or a new matching algorithm. I would require a procedural
composition split and a sequential second environment for a stronger venue
claim.

## Sequential Evidence Addendum

The new Environment B is materially different and the paired return result
against scratch and shuffled transfer is directionally convincing. However,
completion remains below 0.08 and the training protocol is oracle imitation
rather than online MARL. I retain Overall 4/6: this upgrades the evidence from
"no second environment" to "partial transfer signal," but does not resolve the
central significance concern.
