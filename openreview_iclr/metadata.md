# OpenReview Metadata (ICLR)

- **Title:** DecoderSwap-Transfer: Falsifying Coordination Claims Under External Assignment Repair
- **Venue policy baseline:** ICLR 2026 official rules (see `paper_harness/venue_iclr.json`) until ICLR 2027 rules are published.
- **Primary area (proposed):** evaluation methodology / benchmarks for multi-agent representation learning -- a human must map this onto the exact primary-area taxonomy of the target ICLR cycle at submission time.
- **Keywords:** see `openreview_iclr/keywords.txt`.
- **Abstract:** see `openreview_iclr/abstract.txt` (numbers match `paper_iclr/tables/results_v2_macros.tex` and retained JSON under `research/team_transfer/results/`).
- **TL;DR:** see `openreview_iclr/tldr.txt`.

## Compliance status (checked 2026-07-13)

- **Anonymity:** `paper_iclr/main.tex` keeps `\iclrfinalcopy` commented and uses an anonymous author block; no author names, repository owners, hostnames, or credentials appear in `paper_iclr/`. Reproduction commands use repository-relative module paths.
- **Page limit:** the verified build places the main text and
  reproducibility/ethics statements by page 8 of 9 total, with references
  beginning on page 8 and appendix material following. The main-text limit is
  satisfied.
- **Reproducibility statement:** present (`paper_iclr/sections/reproducibility_ethics.tex`).
- **Ethics statement:** present (`paper_iclr/sections/reproducibility_ethics.tex`).
- **Significant LLM-usage disclosure:** present as an appendix section (`paper_iclr/sections/llm_usage.tex`), as required by the ICLR policy baseline.

## Human completion required before submission

- Author identities, affiliations, conflicts, and OpenReview profile fields.
- Final primary-area selection from the live ICLR form.
- Camera-ready deanonymization (`\iclrfinalcopy`) only after acceptance.
- Re-run `make paper-iclr` and the harness validator after any source change.
