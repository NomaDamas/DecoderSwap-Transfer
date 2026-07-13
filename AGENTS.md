# DecoderSwap-Transfer Agent Instructions

This repository is a standalone research artifact. Keep it independent from the
source TactiCall worktree.

## Scope Rules

- Work only on DecoderSwap/team-transfer research code, configs, retained
  structured results, papers, OpenReview metadata, reviews, reports, and
  reproducibility tooling.
- OMX is disabled. Never create or write `.omx/`; use `docs/context/`,
  `docs/plans/`, and explicit artifact directories instead.
- Do not copy or reintroduce TactiCall game code, GRF code, macOS app code,
  Node/client code, caches, build intermediates, secrets, credentials, SSH
  connection material, or model weights.
- Do not delete or mutate the source worktree at
  `/private/tmp/tacticall-team-autoresearch`.
- Do not commit or push unless a user explicitly asks.

## Validation

- Use `make test` for research and harness tests.
- Use `make analyze-retained` before claiming paper-table regeneration.
- Use `make paper` and/or `make paper-iclr` for PDF build validation.
- Use `make secret-scan` and `make manifest-check` before handoff.

## Submission State

- `paper/` is a named preprint.
- `paper_iclr/` is anonymous submission mode. Keep `\iclrfinalcopy` commented,
  keep anonymous authors, and avoid adding author identities or private URLs to
  `paper_iclr/`, `openreview_iclr/`, or submission-facing reports.
