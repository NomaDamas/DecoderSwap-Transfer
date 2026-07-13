# ICML 2026 Submission Check

- Official source checked: ICML 2026 Author Instructions.
- Main-body constraint: at most 8 pages (venue) and at most 4 pages
  (project-internal hard constraint for this submission). The previous build
  ended the body early on page 4; the 2026-07-12 rewrite adds roughly
  one-third of a page of text, budgeted to keep the body within 4 pages.
  Rebuild with `make paper` and confirm the Limitations and Conclusion section
  ends on or before page 4 before submitting.
- Single PDF: references and appendices are included in `paper/main.pdf`.
  `paper/main.pdf` is stale relative to the 2026-07-12 source rewrite until
  `make paper` is rerun.
- File size: below the 50 MB submission limit.
- Paper size: US letter.
- Typesetting: LaTeX with `icml2026.sty`.
- Double blind: **currently violated by an intentional local change** —
  `paper/main.tex` uses `\usepackage[preprint]{icml2026}` with a named author
  and personal email. For the OpenReview double-blind PDF, switch back to
  `\usepackage{icml2026}` and the anonymous author block. No acknowledgements,
  grant numbers, public repository URLs, server hostnames, usernames, or
  credentials appear in the manuscript.
- Critical evidence: decoder-swap, intervention, and sequential transfer
  results are all in the main body rather than supplementary-only.
- Provenance: the appendix states that all reported numbers come from the
  retained local-CPU raw JSON (`execution_provenance.label =
  local-cpu-fallback`); the unretrieved remote GPU run is not cited.
- Appendix: included in the same PDF.
- Supplementary code/data: packaged separately and anonymized.
- Human completion required: OpenReview author profiles, author order,
  conflicts, code-of-conduct confirmation, dual-submission/LLM disclosures,
  anonymization toggle, and final submission click.

## Scientific Claim Check

The paper does not claim a novel Sinkhorn method, capability-conditioning
mechanism, hypernetwork, universal team intelligence, online MARL transfer, or
football transfer. Capability conditioning is treated as prior art (CASH). The
strongest claim is a falsification-oriented evaluation protocol
(DecoderSwap-Transfer) plus its empirical diagnosis: reduced decoder reliance
on controlled configuration shifts and a shuffled-source-controlled sequential
transfer signal with disclosed low absolute completion.
