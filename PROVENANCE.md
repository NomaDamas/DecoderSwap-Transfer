# Provenance and Migration Scope

Migration date: 2026-07-13.

Source worktree: `/private/tmp/tacticall-team-autoresearch`

Source git state at migration:

- Remote: `origin https://github.com/minsing-jin/fc-tackticall.git`
- Branch: `codex/team-transfer-autoresearch-20260712`
- HEAD: `86a4ad73ecfc10047d72a555ab46e115dc738dd8`
- Worktree: dirty; the migrated DecoderSwap artifacts were copied from the
  working tree, including untracked research, paper, report, and submission
  files.

Destination worktree: `/private/tmp/DecoderSwap-Transfer-repo`

- Remote at migration time: `origin https://github.com/NomaDamas/DecoderSwap-Transfer.git`
- Branch: `main`
- HEAD: unborn/empty repository before migration
- No commit or push was performed during migration.

## Copied Scope

- `research/team_transfer/`: research code, tests, local campaign tooling,
  retained JSON/CSV/PDF/PNG results, campaign manifests, shards, and run logs.
  This includes the same-architecture Set-source Environment B transfer control
  that appeared in the shared source worktree during migration.
- `configs/splits/`: frozen Environment A/B split configs.
- `paper/`: named ICML-style preprint source and current `main.pdf`.
- `paper_iclr/`: anonymous ICLR submission-candidate source and current
  `main.pdf`.
- `paper_harness/`: paper validation, sampling, and review-prompt tooling.
- `openreview/`, `openreview_iclr/`: OpenReview metadata, abstracts, TL;DR,
  limitations, lay summary, and keyword text.
- `reviews/`, `reports/`: reviewer simulations, claim evidence, risk,
  reproducibility, prior-work, ICLR review, and gap-analysis reports.
- `submission/`, `submission_iclr/`: retained submission PDFs/zips and their
  source SHA256 files.
- `LICENSE`: copied source license for the migrated original materials.

## Excluded Scope

- TactiCall game/application code: `tacticall/`, `football/`, `macos-native/`,
  `client/`, `docs/` outside DecoderSwap reports, app configs, SwiftPM files,
  Node package files, and game/runtime scripts.
- Source and destination `.git/` internals, virtualenvs, pytest caches, Python
  bytecode, and LaTeX build logs.
- Remote connection material, including the SSH/Rsync Vessl retrieval wrapper
  `research/team_transfer/run_retrievable_vessl_campaign.sh`.
- Secrets and credentials: `.env`, private keys, tokens, credentials, host
  connection material.
- Model weights and checkpoints: `*.pt`, `*.pth`, `*.bin`, `*.safetensors`,
  `actor.*`, `checkpoint*`, and checkpoint directories.
- Bulky transient scratch/build outputs. No copied file exceeded 20 MiB at
  migration time.

## Sanitization Notes

- The copied blocked-state report had a retired Vessl host:port reference. It
  was redacted as remote connection material while preserving the scientific
  blocker: the unretrieved remote GPU campaign is not used as evidence.
- `paper_harness/prompts/iclr_fable_review.md` was adjusted to refer to the
  standalone repository root rather than the source worktree path.
- The source `submission/SHA256SUMS` was stale for the retained ICML PDF/zip.
  The standalone checksum file was updated to match the copied files; the ICLR
  submission checksum file already verified as copied.

## Author and Anonymity State

- `paper/` is intentionally a named preprint with named author metadata.
- `paper_iclr/` is intentionally anonymous: `\iclrfinalcopy` is commented and
  the author block is `Anonymous Authors`.
- Repository-level files such as `LICENSE`, `paper/`, and legacy OpenReview
  metadata may contain author identity because the repository preserves both
  named-preprint and anonymous-submission states. Submission-facing anonymity is
  scoped to `paper_iclr/`, `openreview_iclr/`, and `submission_iclr/`.

## Verification Artifacts

- `SECRET_SCAN.json` records the standalone secret/remote-material scan.
- `ARTIFACT_MANIFEST.sha256` records checksums for the copied and generated
  artifact files.
