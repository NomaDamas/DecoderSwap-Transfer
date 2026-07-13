# Highest-Priority Missing Experiments (ICLR pass, 2026-07-13)

Ordered by how directly each defends the paper's one defensible novelty claim:
DecoderSwap-Transfer as a falsification-oriented attribution protocol.
"Blocker" = an adversarial reviewer can sink the submission without it;
"Future work" = strengthens scope but the current narrow claims stand without it.

## Submission blockers

### B1. Bias-mismatched benchmark (harness unknown: `bias_mismatched_environment`)
Construct a coordination task whose oracle is NOT one-to-one assignment
(many-to-one coverage or temporal precedence). Run the identical T1/T2
protocol. The protocol is validated if it correctly attributes failure when
transport normalization's inductive bias mismatches the oracle — i.e., it can
falsify the demonstration model too, not only the baselines. This is the only
direct answer to the circularity objection, which is currently the paper's
fatal weakness. CPU-scale; reuses the existing generator/harness.

### B2. Same-architecture transfer control (harness unknown: `same_architecture_transfer`)
Transfer a same-capacity Set encoder (and ideally PMA) to Environment B under
frozen, shuffled, and fine-tuned conditions, paired seeds identical to the
transport runs. Without it, the T3 claim "reused structure from the source
representation" is only distinguished from destroyed weights, not from any
trained encoder — a reviewer can attribute the +0.82/+1.01 signal to
Environment A pretraining generically. CPU-scale; the campaign runner already
supports the conditions.

### B3. Seed expansion with preregistered intervals (harness unknown: `seed_stability`)
Rerun the Environment A headline comparisons (joint-OOD Transport-vs-PMA and
Transport-independent-vs-Set+Hungarian) and the Environment B paired contrasts
at ≥10 paired seeds, with the confirmatory interval procedure preregistered in
the repo before execution. Five-seed descriptive bootstraps cannot carry a
protocol paper's headline; the fine-tune-vs-scratch interval [0.01, 1.40]
already grazes zero. CPU-scale but the longest wall-clock item.

### B4. Literature prevalence audit (harness unknown: `real_world_solver_confounds`)
A systematic sample of published team-policy/task-allocation evaluations with
a decoder taxonomy (independent argmax / greedy / Hungarian / Sinkhorn /
planner repair) and claim-attribution coding: does the paper attribute
coordination to the representation while evaluating through a repairing
decoder? Even a modest audit (~30-50 papers) converts the motivating premise
from asserted to measured and is the significance case for an
evaluation-methodology paper at ICLR. Reading effort, no compute. (If dropped,
the current honest-disclosure wording keeps the paper truthful but leaves Q4
weak — treat as blocking for acceptance, not for integrity.)

## Future work (do not block, disclose as absent)

### F1. Sample-efficiency curves (harness unknown: `sample_efficiency`)
Return/completion at multiple downstream data budgets with paired seeds, to
show frozen transfer shifts the learning curve rather than one terminal
checkpoint. Strengthens T3 but the narrow paired-difference claim stands.

### F2. Direct coordination metrics (harness unknown: `direct_coordination_metric`)
Collision topology, mutual-exclusion consistency, and agent-task
counterfactual sensitivity alongside oracle-normalized utility. Reduces
metric monoculture; current collision-rate + accuracy reporting is a
defensible minimum.

### F3. Stronger sequential baselines
Centralized specialist and a faithful CASH reproduction in Environment B.
Already disclosed as missing; they bound the transfer signal's value but do
not affect the attribution logic.

### F4. Imitation-ceiling calibration for Environment B
Report the sequential oracle's own completion under the evaluation protocol
and a large-data behavior-cloning ceiling, so "low-data regime" and
"environment too hard" are separable. Cheap and clarifying; folds into B2's
campaign if run together.

### F5. Real-domain case study
Audit one published policy+solver system (robot task allocation, fleet
dispatch) with T1 decoder swaps. High impact, out of scope for the current
synthetic-diagnostic framing.
