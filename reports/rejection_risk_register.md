# Rejection Risk Register

Updated 2026-07-12 after the DecoderSwap-Transfer submission rewrite.

| Rank | Risk | Current mitigation | Residual status |
| ---: | --- | --- | --- |
| 1 | Significance: protocol plus partial transfer signal with sub-0.08 Environment B completion is judged not enough (meta-review: weak reject / borderline). | Protocol-first framing; negative results and inconclusive Size-L comparison kept in the main body; claims scoped to diagnosis. | High. This is the decisive acceptance question. |
| 2 | Benchmark oracle matches the transport inductive bias (circularity). | Circularity addressed head-on in Limitations; protocol conclusions (baseline decoder reliance, shuffled-source control) decoupled from which model wins. | Fatal for any architecture-superiority claim; contained for the protocol claim. |
| 3 | Missing strong sequential baselines: centralized specialist, faithful CASH reproduction, same-architecture Set transfer control, sample-efficiency curves. | Disclosed in Limitations and checklist; no Tier A/B claim made. | High. |
| 4 | Five seeds are weak. | Paired descriptive bootstrap; raw per-seed results retained; no confirmatory language. | Medium-high. |
| 5 | Composition split is small and hand-authored; task count covaries with team size. | Disclosed tuple support and coupling. | Medium. |
| 6 | PMA search budget differs (9 vs 3 candidates). | Disclosed; asymmetry favors the baseline. | Low-medium. |
| 7 | Capability tests mistaken for causality. | Corruption vs relabeled counterfactual separated and framed as stress tests. | Mitigated. |
| 8 | Sinkhorn or capability conditioning presented as novel. | Explicit non-claims paragraph; CASH cited as prior art for capability conditioning. | Mitigated. |
| 9 | Provenance: remote results asserted without retrievable evidence. | Appendix and checklist cite only the local-CPU raw JSON (`local-cpu-fallback`); the unretrieved remote run is explicitly not provenance. | Mitigated. |
| 10 | Double-blind violation: `paper/main.tex` currently uses the `preprint` option with a named author and personal email. | Flagged in `openreview/metadata.md` and the submission check; must be reverted to anonymous mode before OpenReview upload. | Fatal if submitted as-is; trivial to fix. |
| 11 | Stale PDF: `paper/main.pdf` predates the 2026-07-12 source rewrite. | Rebuild with `make paper` and verify the body ends within 4 pages. | Open until rebuilt. |
