# ICLR Criteria and Current Gap Analysis

## Policy Baseline

As of 2026-07-13, the latest public official rules are ICLR 2026. This
artifact prepares an ICLR 2027 candidate without assuming unpublished 2027
rules. The official 2026 baseline requires anonymous review, at most nine
main-text pages, official style, and disclosure of significant LLM involvement.
It recommends reproducibility and ethics statements.

## Reviewer Questions

1. What specific problem does the paper tackle?
2. Is the approach well motivated and well placed in the literature?
3. Do the results support the claims with scientific rigor?
4. Does the work add new, relevant, impactful knowledge for ICLR?

## Current Strengths

- The question is falsifiable and narrower than an architecture-superiority
  claim.
- Numeric claims trace to retained JSON and paired seeds.
- Decoder swaps, shortcut removal, shuffled-source transfer, and capability
  interventions target distinct alternative explanations.
- Negative results and inconclusive comparisons remain visible.

## Submission Blockers

- Significance remains vulnerable because Environment B completion is below
  0.08 and no real domain demonstrates the confound.
- The assignment oracle aligns with the transport inductive bias.
- Missing sequential controls include a faithful CASH baseline, centralized
  specialist, same-architecture Set transfer, and sample-efficiency curves.
- Five seeds support descriptive rather than confirmatory uncertainty.

## Harness Decision

The paper can be prepared as an ICLR evaluation-methodology submission, but the
harness must not mark it submission-ready merely because formatting passes.
The highest-value next evidence is an inductive-bias-mismatched environment,
matched sequential baselines, and a literature audit showing that solver
attribution is a recurring evaluation problem.
