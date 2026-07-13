# Ralph Context: DecoderSwap Repository Migration

- Task: Create a standalone DecoderSwap-Transfer research repository from the existing TactiCall research worktree.
- Desired outcome: Independent code, configurations, structured results, paper sources/PDF, reviews, and reproducibility commands without game-development dependencies.
- Source: `/private/tmp/tacticall-team-autoresearch`.
- Constraints: Copy first; do not delete source; exclude secrets, credentials, unrelated game code, caches, large transient files, and model weights; preserve provenance.
- Unknowns: Empty destination repository needs initial structure and governance.
- Likely touchpoints: `research/team_transfer/`, `paper/`, `openreview/`, `reviews/`, `reports/`, `configs/`, `Makefile`.
- Validation: Secret scan, tests, paper build, artifact traceability, and standalone README/reproduction check.
