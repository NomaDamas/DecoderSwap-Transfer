# DecoderSwap-Transfer: Project Brief

## One-Sentence Summary

DecoderSwap-Transfer tests whether multi-agent coordination is genuinely
encoded in a policy's outputs or is supplied afterward by an external
assignment solver.

## Problem

A team policy often predicts a score for each possible agent-role pairing.
Evaluation then applies Hungarian, Sinkhorn, or another matching algorithm to
produce the final assignment. This can hide a scientific confound: the policy
may not have learned a coherent team assignment, while the external solver
repairs its output.

## Method

Train the same policy representation once, then swap only the output decoder:

1. Independent decoding chooses assignments without global repair.
2. Sinkhorn decoding imposes a soft matching structure.
3. Hungarian decoding computes a globally consistent assignment.
4. Performance differences measure reliance on the external decoder.
5. Capability, team-size, task-composition, dropout, and joint shifts test the
   result outside the training distribution.

## Main Result

The transport-normalized representation retained more utility under independent
decoding than generic Set and validation-selected PMA baselines on joint OOD.
Its independent utility was `0.909`, compared with `0.741` for PMA. The paired
five-seed difference was `+0.169`, with a descriptive interval of
`[+0.140, +0.204]`.

A second sequential stress test found that transport-source transfer
outperformed same-architecture generic Set-source transfer. However, absolute
completion remained below `0.08`, so this is evidence of a narrow transfer
signal rather than a solved control problem.

## Contribution

The primary contribution is not a new matching algorithm. It is a
**falsification protocol**:

> Swap the decoder while holding the learned score representation fixed, then
> measure whether coordination survives without external assignment repair.

This separates policy-level coordination evidence from solver-level assistance
and provides a more defensible evaluation for variable-team learning systems.

## Honest Boundary

The project currently supports a decoder-reliance diagnostic and partial
sequential transfer evidence. It does not yet prove general team intelligence,
online MARL, language-conditioned coordination, or football transfer.

## Start Here

- Paper: `submission/icml2026_submission.pdf`
- Main experiments: `research/team_transfer/run_experiments.py`
- Sequential control: `research/team_transfer/run_sequential_transfer.py`
- Final evidence report: `reports/final_research_report.md`
- Reproduction commands: `README.md`
