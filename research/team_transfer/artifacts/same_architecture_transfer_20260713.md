# Same-Architecture Transfer Control

## Targeted rejection risk

Strongest unresolved risk addressed: Environment B transfer could be a generic
pretraining artifact rather than evidence that the transport-normalized source
representation matters. This targets the missing same-architecture Set transfer
control called out in the reviewer simulations and risk register.

## Config

Command:

```bash
python3 -m research.team_transfer.run_sequential_transfer --device cpu --methods set_transfer_frozen set_transfer_finetune set_transfer_shuffled --seeds 11 23 37 41 53 --output research/team_transfer/results/same_architecture_transfer_20260713.json
```

Analysis command:

```bash
python3 -m research.team_transfer.analyze_same_architecture_transfer --baseline-campaign-dir research/team_transfer/results/local_sequential_campaign_20260712 --same-architecture-output research/team_transfer/results/same_architecture_transfer_20260713.json --output research/team_transfer/results/same_architecture_transfer_analysis_20260713.json
```

- Device: CPU.
- Seeds: `11`, `23`, `37`, `41`, `53`.
- Source pretrain: Set Transformer, hidden `64`, train examples `768`,
  validation examples `192`, batch size `128`, epochs `10`, learning rate
  `0.002`.
- Sequential train: hidden `64`, train episodes `320`, eval episodes `96`,
  batch size `32`, epochs `10`, learning rate `0.002`, weight decay `0.0001`.
- Baseline controls reused from `local_sequential_campaign_20260712`: scratch,
  transport frozen, transport fine-tuned, transport shuffled.

## Structured outputs

- Raw run: `research/team_transfer/results/same_architecture_transfer_20260713.json`.
- Derived analysis: `research/team_transfer/results/same_architecture_transfer_analysis_20260713.json`.
- Derived CSV: `research/team_transfer/results/same_architecture_transfer_analysis_20260713.csv`.

## Result

| Method | Held-out return ratio | Completion | Action accuracy |
| --- | ---: | ---: | ---: |
| Scratch | -9.160 | 0.0357 | 0.5256 |
| Transport frozen | -8.340 | 0.0524 | 0.5131 |
| Transport fine-tuned | -8.460 | 0.0706 | 0.5235 |
| Transport shuffled | -9.349 | 0.0269 | 0.5015 |
| Set frozen | -9.521 | 0.0364 | 0.5215 |
| Set fine-tuned | -9.458 | 0.0282 | 0.4915 |
| Set shuffled | -9.483 | 0.0235 | 0.5269 |

Key paired return contrasts:

| Contrast | Mean | 95% descriptive interval |
| --- | ---: | ---: |
| Set frozen - scratch | -0.362 | [-1.150, +0.348] |
| Set fine-tuned - scratch | -0.299 | [-0.666, +0.056] |
| Set frozen - Set shuffled | -0.038 | [-0.854, +0.757] |
| Set fine-tuned - Set shuffled | +0.025 | [-0.256, +0.356] |
| Transport frozen - Set frozen | +1.182 | [+0.597, +1.668] |
| Transport fine-tuned - Set fine-tuned | +0.998 | [+0.508, +1.670] |

## Claim impact

The result reduces the same-architecture transfer-control rejection risk:
generic Set Transformer pretraining does not reproduce the positive Environment
B transfer signal. The retained transport source remains better than the Set
source under both frozen and fine-tuned transfer on the paired seeds.

This strengthens only the narrow attribution claim that the transport source
representation is not interchangeable with a generic same-capacity Set encoder
in this Environment B protocol. It does not establish broad reusable-team
representation learning.

## Limitations

- Five paired seeds remain descriptive rather than confirmatory.
- Absolute Environment B completion remains low.
- The experiment still uses oracle-imitation training, not online MARL.
- Faithful CASH, centralized specialist, and sample-efficiency curves remain
  absent.
- Local CPU provenance is reproducible but does not replace accelerator-scale
  evidence.
