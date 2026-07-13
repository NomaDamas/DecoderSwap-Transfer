# Risk Register

| Risk | Severity | Mitigation | Residual limitation |
| --- | --- | --- | --- |
| Sinkhorn gains are structurally expected from collision suppression. | Critical | Describe the method as transport-normalized set attention, not a novel matching algorithm; report decoder swaps and collision rates. | Encoder-only causality is not isolated. |
| Synthetic generator favors pairwise matching. | Critical | Exact oracle, held-out compositions, joint shift, and explicit limitation language. | No temporal, strategic, or higher-order coordination. |
| PMA query count is coupled to task types. | High | Sweep 2/4/8 queries and select by validation; remove task-type one-hot in the primary benchmark. | Task count remains bounded by five. |
| External decoder repairs weak representations. | High | Report independent, external Sinkhorn, and Hungarian decoding plus decoder reliance gap. | Gap is a diagnostic, not a universal quality measure. |
| Capability corruption is mistaken for causal evidence. | High | Separate original-truth input corruption from relabeled counterfactual adaptation; name both explicitly. | Neither identifies which internal features are causal. |
| Environment B transfer is generic pretraining rather than transport-specific. | High | Added same-architecture Set-source frozen/fine-tune/shuffled transfer control over seeds 11/23/37/41/53. | Mitigated for generic Set pretraining; CASH/centralized specialists and sample-efficiency curves remain absent. |
| Best-of-N tuning leaks test information. | High | Select only on a separate IID validation set and evaluate fixed tests afterward. | Search budget is small and not exhaustive. |
| Five seeds overstate reliability. | High | Use paired effects and bootstrap intervals; avoid universal significance language. | Bootstrap over five paired seed means is weak evidence. |
| Cardinality leaks through padding masks. | Medium | Disclose that variable-set models observe cardinality; remove explicit task-type identity. | Cardinality itself is not hidden. |
| Local CPU execution differs from accelerator training. | Low | Store exact seeds/configs/results and use deterministic bounded batches. | No compute-scaling claim. |
