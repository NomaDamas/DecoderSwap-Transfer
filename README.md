# DecoderSwap-Transfer

Standalone research artifact for DecoderSwap-Transfer, a falsification-oriented
protocol for separating learned team-coordination representations from external
assignment repair.

This repository is intentionally research-only. It contains DecoderSwap/team
transfer code, retained structured results, paper sources/PDFs, OpenReview text,
reviews, reports, and reproducibility tooling. It does not contain TactiCall
game code, Google Research Football code, credentials, caches, model weights, or
remote connection material.

## Current Paper State

- `paper/` is the named ICML-style preprint source. `paper/main.tex` uses the
  ICML preprint option and named author metadata.
- `paper_iclr/` is the anonymous ICLR submission-candidate source.
  `\iclrfinalcopy` remains commented and `\author{Anonymous Authors}` is active.
- `submission/` and `submission_iclr/` retain the corresponding PDF/zip
  submission packages and their source SHA256 files.

## Quick Start

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
make test
make analyze-retained
make paper-iclr
make secret-scan
make manifest
make manifest-check
```

`tectonic` is required for paper builds. If it is not on `PATH`, run
`make TECTONIC=/path/to/tectonic paper-iclr`.

## Main Commands

```bash
make test                 # research and harness tests
make analyze-retained     # regenerate tables/figures from retained JSON
make paper                # build named preprint under paper/
make paper-iclr           # build anonymous ICLR candidate under paper_iclr/
make paper-harness-validate
make reproduce-main       # local CPU reproduction path from retained workflow
make secret-scan          # scan text sources for secrets/remote wrappers
make manifest             # write ARTIFACT_MANIFEST.sha256
make manifest-check       # verify ARTIFACT_MANIFEST.sha256
```

Full experiment reproduction can be materially slower than the validation
commands. The retained result JSON files under `research/team_transfer/results/`
are the source of the paper tables, figures, and claim-evidence reports.

## Artifact Map

- `research/team_transfer/` - benchmark environments, models, runners, analysis,
  tests, retained raw JSON/CSV/figure artifacts, and local campaign shards.
- `research/team_transfer/artifacts/same_architecture_transfer_20260713.md` -
  same-architecture Set-source Environment B transfer control added on
  2026-07-13.
- `configs/splits/` - frozen split definitions for Environment A/B.
- `paper/` - named preprint paper source and `main.pdf`.
- `paper_iclr/` - anonymous ICLR paper source and `main.pdf`.
- `paper_harness/` - venue-aware validation and review-prompt tooling.
- `openreview/`, `openreview_iclr/` - OpenReview metadata text.
- `reviews/`, `reports/` - reviewer simulations, claim audits, risk registers,
  reproducibility reports, and ICLR gap analysis.
- `PROVENANCE.md` - source worktree, copied/excluded scope, and anonymity notes.
- `ARTIFACT_MANIFEST.sha256` - generated checksums for the standalone artifact.
- `SECRET_SCAN.json` - generated secret-scan evidence.

## Boundaries

Do not import from, depend on, or copy back to the TactiCall game repository.
Do not add private keys, tokens, `.env` files, model checkpoints, local caches,
or SSH/Vessl connection wrappers. Keep the ICLR submission source anonymous
until a human explicitly switches it to camera-ready mode.
