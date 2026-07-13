# Problem Formulation

## Scientific Question

Can a capability-conditioned team representation coordinate unseen
combinations of agents, capabilities, population sizes, task compositions, and
agent availability better than identity-conditioned, flat, monolithic, or
decoder-dependent alternatives?

## Formal Objects

- A team configuration is a variable-size set of agents with capability vectors,
  local observations, action constraints, and availability state.
- A task is a compositional objective that may require assignment, coordination,
  reconfiguration, or sequential execution.
- A team representation is shared computation that conditions agent-specific
  decisions without relying on fixed agent identities.
- Generalization is evaluated only on frozen held-out configurations that are
  excluded from model and hyperparameter selection.

## Falsification Boundary

The broad hypothesis fails if a capacity-matched flat or fixed-identity model
matches the proposed representation under the same splits and compute, if an
external decoder explains the gain, or if Environment B transfer does not
improve zero-shot performance or sample efficiency.

## Current Evidence

Environment A supports a narrower Tier C decoder-reliance diagnostic. Tier A/B
requires a materially different sequential Environment B, frozen versus
fine-tuned transfer, shuffled/no-capability controls, multiple seeds, and a
representation intervention. Those claims remain blocked until retrieved raw
results pass the campaign gates.
