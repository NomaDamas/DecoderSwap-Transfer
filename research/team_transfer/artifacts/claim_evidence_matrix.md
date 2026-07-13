# Claim-Evidence Matrix

| Claim | Required evidence | Artifact | Status |
| --- | --- | --- | --- |
| Transport normalization reduces external-decoder reliance. | High independent utility and smaller Hungarian-minus-independent gap than Set/PMA across paired seeds. | `results/summary_v2.json`, `paper/tables/decoder_v2_table.tex` | Supported in this synthetic benchmark. |
| The effect survives PMA query-count control. | PMA-2/4/8 selected per seed using validation only; fixed tests after selection. | `results/raw_results_v5_auditable_noonehot.json`, `results/paired_effects_v2.json` | Supported on all tested splits; five-seed uncertainty remains limited. |
| The effect survives removal of explicit task-type IDs. | Train and evaluate with task-type one-hot entries zeroed. | `results/raw_results_v5_auditable_noonehot.json` | Supported in the primary no-onehot experiment; the historical one-hot run is not a matched V5 ablation. |
| The policy is sensitive to corrupted capability input. | Add noise to observed capabilities while scoring against original agents and oracle. | `results/capability_interventions_v2.json` | Supported as input-corruption sensitivity, not causal evidence. |
| The policy remains effective under a relabeled capability world. | Add capability noise, recompute labels/oracle, and evaluate in the changed world. | `results/raw_results_v5_auditable_noonehot.json` | Stress-test evidence only; not direct policy-adaptation or causal evidence. |
| Transport independent decoding beats Set plus Hungarian under joint shift. | Paired interval excludes zero. | `results/paired_effects_v2.json` | Supported on joint OOD: mean +0.052, interval [+0.018,+0.092]. Size-L remains inconclusive. |
| Environment B transfer is not explained by generic same-architecture Set pretraining. | Frozen/fine-tuned Set-source transfer, Set-source shuffled control, and paired comparison to retained transport transfer controls. | `results/same_architecture_transfer_20260713.json`, `results/same_architecture_transfer_analysis_20260713.json`, `artifacts/same_architecture_transfer_20260713.md` | Supported narrowly: Set frozen minus scratch mean -0.362, interval [-1.150,+0.348]; Transport frozen minus Set frozen mean +1.182, interval [+0.597,+1.668]. |
| Sinkhorn, latent queries, or dynamic teams are individually novel. | Prior-art absence. | Related-work audit | Explicitly unsupported. |
| Results imply sequential MARL, language, or football transfer. | Online MARL, language, or football-domain evaluation. | None | Explicitly unsupported. |
