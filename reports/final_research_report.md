# Final Research Report

## Confirmed Findings

- The initial PrimitiveSet novelty hypothesis failed strong review because its
  latent-query count matched task types and key controls were absent.
- In the no-task-type-one-hot benchmark, a Set Transformer with an internal
  train-time transport bottleneck has much higher independent-decoder utility
  and lower collision rates than generic Set/PMA baselines.
- External Hungarian decoding recovers much of the generic baselines' loss.
  Therefore the supported result is reduced decoder reliance, not proven
  encoder-only representation superiority.
- PMA remains weaker after validation selection across 2/4/8 queries and three
  training configurations per query count.
- On joint OOD, Transport independent decoding reaches 0.909 utility versus
  0.741 for validation-selected PMA. The paired difference is +0.169 with a
  descriptive five-seed bootstrap interval of [+0.140, +0.204].
- The joint decoder-reliance gaps are 0.056 for Transport, 0.137 for PMA, and
  0.182 for Set. Transport independent also exceeds Set+Hungarian by +0.052 on
  joint OOD, interval [+0.018, +0.092], while Size-L remains inconclusive.

## Partial Evidence

- Held-out team size, capability, task support, targeted dropout, and joint
  shifts are tested, but they are not a clean factorial design.
- Capability noise with recomputed truth tests performance under a relabeled
  capability--oracle world, but does not directly establish policy adaptation
  or identify a causal latent factor.
- Five paired seeds provide descriptive uncertainty only.
- External Sinkhorn can exceed Hungarian in oracle-normalized utility because
  the learned-score objective and hidden benchmark utility can disagree. The
  experiment does not identify which mismatch component dominates.
- In a materially different sequential partial-observation stress test,
  frozen transfer improves held-out oracle-return ratio over scratch by 0.820
  with a descriptive paired interval of [0.405, 1.222], and over shuffled
  transfer by 1.009 [0.639, 1.395].
- Fine-tuned transfer improves over scratch by 0.700 [0.010, 1.396].
- Absolute held-out completion remains low: 0.052 frozen, 0.071 fine-tuned,
  and 0.036 scratch. This is a transfer signal, not a solved environment.

## Failed or Blocked Claims

- A new latent-query primitive architecture: rejected.
- A new Sinkhorn or matching algorithm: rejected by prior art.
- Broad reusable team representation transfer: still blocked by missing
  faithful CASH/centralized baselines and low absolute Environment B success.
- Online sequential MARL, language, or football transfer: not tested.
- Tier A claim: blocked. Tier B remains a candidate rather than a confirmed
  paper claim.

## Specification Coverage

| Required baseline/ablation | Evidence | Status |
| --- | --- | --- |
| Independent/local policy | Historical `raw_results.json` | Completed |
| Fixed agent identity | Historical `raw_results.json` | Completed |
| Flat capability model | Historical `raw_results.json` | Completed |
| Capacity-matched generic set model | Historical `capacity_matched_results.json` | Completed |
| PMA latent-role/query family | V5 raw results | Completed |
| Oracle assignment | Exact Hungarian oracle | Completed |
| Centralized monolithic sequential MARL | None | Not implemented |
| Dynamic graph MARL | None | Not implemented |
| Environment-specific specialist | None | Not implemented |
| Freeze/fine-tune cross-environment transfer | Local sequential campaign | Partial; positive return signal, low completion |
| Shuffled pretraining control | Local sequential campaign | Completed |
| No-capability sequential ablation | Local sequential campaign | Completed |
| Capability corruption and changed-world relabeling | V5 raw results | Completed as stress tests |

Missing mandatory Tier A/B controls are disclosed rather than counted as
successful ablations.

## Autoresearch Evolution

The workflow evolved from metric optimization to rejection-risk reduction:
bug-invalid runs were discarded; novelty was red-teamed; PMA and structured
decoders were added; task-type IDs were removed; invalid capability
interpretations were corrected; losing validation candidates were retained; and
the paper claim was downgraded when the strongest baseline erased the headline
advantage.

## Strongest Honest Paper

The current artifact combines a Tier C decoder-reliance diagnostic with partial
Tier B-style sequential transfer evidence. It shows that much of the generic
set baselines' observed gain can depend on an external matching decoder and
that transport pretraining produces a positive held-out return signal in a
distinct sequential stress test. Low absolute completion and missing strong
sequential baselines prevent the broader representation claim.
