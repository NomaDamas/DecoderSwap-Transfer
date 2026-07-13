<div align="center">

# DecoderSwap-Transfer

### Does the policy learn team coordination, or does the assignment solver supply it?

A falsification protocol for separating learned coordination from external
matching decoders under unseen team configurations.

[Read the ICML 2026 preprint](submission/icml2026_submission.pdf) |
[Project brief](docs/project-brief.md) |
[Experiment code](research/team_transfer/) |
[Evidence report](reports/final_research_report.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-1f6feb)
![Tests](https://img.shields.io/badge/tests-24%20passed-238636)
![Artifact](https://img.shields.io/badge/artifact-reproducible-8250df)
![Claims](https://img.shields.io/badge/claims-evidence--gated-c69026)

</div>

---

## The Idea

Multi-agent systems are often evaluated after a powerful assignment algorithm
has converted policy scores into final agent-to-role decisions. High task
performance may therefore come from the external solver rather than from
coordination learned by the policy.

**DecoderSwap tests where the coordination actually lives.**

```mermaid
flowchart LR
    A[Team observations<br/>and capabilities] --> B[Learned policy<br/>score map]
    B --> C1[Independent decoder]
    B --> C2[Sinkhorn decoder]
    B --> C3[Hungarian decoder]
    C1 --> D[Team assignment]
    C2 --> D
    C3 --> D
    D --> E[Utility, collisions,<br/>OOD transfer]
```

If a method looks strong only after Hungarian or Sinkhorn decoding, its apparent
coordination may be solver-dependent. A representation that remains effective
under independent decoding provides stronger evidence that useful assignment
structure exists in the learned score map itself.

## What We Found

The current evidence supports a **narrow decoder-reliance diagnostic**, not a
claim of universal team intelligence.

| Result | Evidence |
| --- | ---: |
| Transport independent utility on joint OOD | `0.909` |
| Validation-selected PMA independent utility | `0.741` |
| Paired difference | `+0.169` |
| Descriptive five-seed interval | `[+0.140, +0.204]` |
| Transport independent vs. Set + Hungarian | `+0.052` |
| Descriptive interval | `[+0.018, +0.092]` |

The sequential transfer stress test also produced a positive but limited
signal:

- Transport frozen minus same-architecture Set frozen: `+1.182`
  held-out return ratio, interval `[+0.597, +1.668]`.
- Transport fine-tuned minus Set fine-tuned: `+0.998`, interval
  `[+0.508, +1.670]`.
- Absolute Environment B completion remains below `0.08`; this is not a solved
  sequential environment.

See the [final research report](reports/final_research_report.md) and
[same-architecture control](research/team_transfer/artifacts/same_architecture_transfer_20260713.md)
for the complete claim boundaries.

## Experiment Code

Yes, the full retained experiment implementation is included.

| Path | Purpose |
| --- | --- |
| `research/team_transfer/models.py` | Set, PMA, and transport-normalized models |
| `research/team_transfer/benchmark.py` | Synthetic variable-team benchmark |
| `research/team_transfer/sequential_benchmark.py` | Sequential partial-observation stress test |
| `research/team_transfer/run_experiments.py` | Main decoder-swap campaign |
| `research/team_transfer/run_sequential_transfer.py` | Frozen, fine-tuned, shuffled, and same-architecture transfer controls |
| `research/team_transfer/run_full_campaign.py` | Multi-seed campaign orchestration |
| `research/team_transfer/analyze_v2.py` | Main retained-result analysis |
| `research/team_transfer/analyze_same_architecture_transfer.py` | Transfer-control analysis |
| `research/team_transfer/results/` | Raw JSON, CSV, campaign shards, and generated figures |

Frozen train/test definitions live under `configs/splits/`.

## Quick Start

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"

make test
make analyze-retained
make paper
make manifest-check
```

Run the main retained protocol:

```bash
python3 -m research.team_transfer.run_experiments \
  --device cpu \
  --no-task-one-hot \
  --methods set_transformer pma_2 pma_4 pma_8 transport_set \
  --seeds 11 23 37 41 53 \
  --output research/team_transfer/results/reproduction.json
```

Run the same-architecture transfer control:

```bash
python3 -m research.team_transfer.run_sequential_transfer \
  --device cpu \
  --methods set_transfer_frozen set_transfer_finetune set_transfer_shuffled \
  --seeds 11 23 37 41 53 \
  --output research/team_transfer/results/set_transfer_reproduction.json
```

## Paper and Artifact Map

| Location | Contents |
| --- | --- |
| `paper/` | Named ICML-style preprint source and PDF |
| `submission/icml2026_submission.pdf` | Current ICML 2026 preprint PDF |
| `paper_iclr/` | Anonymous ICLR submission-candidate source |
| `submission/archive/` | Preserved standalone PDF versions with checksums |
| `openreview/`, `openreview_iclr/` | OpenReview metadata and submission text |
| `reports/` | Claim-evidence audits, reviewer simulations, risks, and limitations |
| `paper_harness/` | Paper validation and adversarial review tooling |
| `ARTIFACT_MANIFEST.sha256` | Repository artifact integrity manifest |

The file at
`submission/archive/DecoderSwap-Transfer_ICML2026_Preprint.pdf` is byte-for-byte
identical to the requested Downloads preprint, with SHA-256:

```text
ffbccb646317fa3d965c7156fb305b5bddf7c3496fff581c6e1bf7a267cfce3c
```

## Scope and Limitations

This repository does **not** establish:

- general-purpose multi-agent coordination;
- online MARL or football transfer;
- language grounding;
- a new Hungarian or Sinkhorn algorithm;
- high-success sequential control.

It provides a reproducible way to ask a sharper question: **how much of the
observed coordination is encoded by the policy, and how much is repaired by the
decoder?**

## Repository Boundary

This is a standalone research repository. It intentionally excludes TactiCall
game code, Google Research Football, private infrastructure, credentials,
model weights, caches, and remote connection material. See
[PROVENANCE.md](PROVENANCE.md) for migration and sanitization details.
