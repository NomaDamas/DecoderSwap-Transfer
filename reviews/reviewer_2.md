# Reviewer 2: Originality and Related Work

## Scores

- Soundness: 3/4
- Presentation: 3/4
- Significance: 2/4
- Originality: 2/4
- Overall: 3/6
- Confidence: 4/5

## Review

Deep Sets, Set Transformer/PMA, Gumbel-Sinkhorn, COPA, and heterogeneous-agent
MARL already cover the individual ingredients. The paper is appropriately
explicit that novelty lies only in the controlled conjunction of decoder swap,
shortcut removal, capability tests, and held-out team configurations. This is
useful as a diagnostic artifact but not yet a major algorithmic contribution.
The mixed result against Set+Hungarian should remain prominent: the V5 paired
interval is positive on joint OOD but inconclusive on held-out larger teams.

## Sequential Evidence Addendum

CASH makes capability-conditioned shared policies themselves non-novel. The
shuffled-source control is useful, but a faithful CASH-style baseline and
same-architecture Set transfer control are still absent. I retain Overall 3/6
and Originality 2/4. The most defensible novelty is the combined evaluation
protocol, not a new architecture.
