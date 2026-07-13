# Prior Work Matrix

| Area | Representative work | Covered idea | Remaining boundary |
| --- | --- | --- | --- |
| Permutation-invariant sets | Deep Sets; Set Transformer | Variable-size set encoding | Does not establish transferable coordination |
| Differentiable matching | Gumbel-Sinkhorn | Learned soft permutations | Transport itself is not novel |
| Dynamic team composition | COPA | Coach-player adaptation | Does not isolate capability-conditioned representation transfer |
| Capability-conditioned shared policies | CASH (2025) | Shared hypernetwork conditioned on team capabilities for unseen agents and teams | Makes capability conditioning itself non-novel; requires matched transfer and intervention evidence |
| Heterogeneous MARL | HARL | Heterogeneous agents and policies | Often tied to fixed agent classes or training configurations |
| Mean-field MARL | MF-MARL; permutation-invariant policy optimization | Population summaries and invariance | Weak for explicit compositional assignment and intervention |
| Compositional RL | Environment generation for zero-shot compositional RL | Held-out task composition | Not specifically team-configuration transfer |

## Novelty Test

The defensible novelty is the conjunction of a frozen held-out
team-configuration protocol, decoder-swap diagnostics, and cross-environment
representation-transfer/intervention tests. Capability conditioning itself is
not novel given CASH. No individual architecture component, latent query,
attention block, hypernetwork, or Sinkhorn operation is claimed as novel.

## Current Decision

The existing evidence supports only the decoder-reliance diagnostic. The
cross-environment representation claim must remain absent from the abstract
until Environment B raw artifacts are retrieved and pass capacity, leakage,
seed, and intervention gates.

The implemented `capability_hypernet` is a CASH-inspired local baseline that
tests the core capability-conditioned shared-weight alternative. It is not
presented as a faithful reproduction of CASH.
