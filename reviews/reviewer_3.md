# Reviewer 3: Reproducibility

## Scores

- Soundness: 3/4
- Presentation: 4/4
- Significance: 2/4
- Originality: 2/4
- Overall: 4/6
- Confidence: 4/5

## Review

The artifact records exact seeds, candidate configurations, losing validation
metrics, raw per-seed results, generated tables, decoder controls, and tests for
permutation behavior, no-onehot split separation, intervention semantics, and
transport gradients. The Vessl launcher preserves independent shard logs.
Remaining weaknesses are statistical and scientific rather than
reproducibility failures: five seeds are weak, and there is no second
environment or sequential validation.

## Sequential Evidence Addendum

The second environment now has 25 validated method/seed shards, a manifest,
logs, a tarball, SHA256 checksum, paired analysis, and generated paper table.
The former reproducibility objection is resolved for the local CPU campaign.
Scientific limitations remain, so I retain Overall 4/6.
