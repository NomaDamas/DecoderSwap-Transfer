# Reviewer Simulations

## Historical PrimitiveSet Review

Three hostile reviews of the first PDF converged on the same blockers:

- four latent queries matched four task types;
- PMA/query-count controls were absent;
- all-zero capabilities made agents exchangeable;
- independent argmax confounded representation and matching;
- five seeds could not support broad significance language;
- no sequential MARL or football claim was justified.

The PrimitiveSet novelty claim was rejected rather than repaired rhetorically.

## Transport Diagnostic Red Team

Three further read-only reviews audited the revised code, statistics, and
related-work boundary.

### Critical Findings

1. Transport normalization is exactly aligned with the benchmark's one-to-one
   oracle and collision-sensitive utility. Its gain cannot be interpreted as
   encoder-only representation superiority.
2. Set/PMA recover much of their utility with Hungarian decoding. Transport
   independent versus Set+Hungarian is positive on joint OOD under the final V5
   five-seed bootstrap, but remains inconclusive on size-large.
3. The hand-authored 7/4 composition support, task-count coupling, and
   strongest-agent dropout are not broad compositional generalization.
4. PMA validation selection spans 2/4/8 queries and three training configs,
   giving it nine candidates versus three for Set and Transport.
5. Capability shuffle with original labels is a wrong-world sensitivity probe,
   not causal evidence. Noise against original truth is input corruption.
6. Early raw results kept only the winning training config. V5 retains every
   candidate validation metric, selected index, and fixed-test result for the
   winner, making selection auditable without storing model weights.

### Revisions Applied

- Narrowed the title and claim from representation transfer to decoder reliance.
- Added external Sinkhorn and Hungarian decoder controls.
- Made no-task-type-one-hot the primary benchmark.
- Replaced the shuffle headline with two explicitly different tests:
  input corruption against original truth and a relabeled capability
  counterfactual with recomputed oracle.
- Added no-onehot composition-separation and transport-gradient tests.
- Added a same-architecture Set-source Environment B transfer control; generic
  Set pretraining does not reproduce the transport transfer signal.
- Disclosed PMA's larger family-selection budget.
- Added explicit limitations for small hand-authored composition support,
  task-count coupling, targeted dropout, five seeds, and synthetic supervision.
- Kept sequential MARL, language grounding, and football transfer unsupported.

## Current Verdict

The artifact supports a narrow finding:

> On this controlled assignment diagnostic, putting soft one-to-one transport
> inside the trainable policy reduces reliance on an external matching decoder.

It does not establish a novel matching algorithm, encoder-only causal
superiority, broad variable-team MARL generalization, or football performance.
