# DecoderSwap-Transfer Handoff

Use `AGENTS.md` first for repository policy. This file records the standing
handoff for future agents.

## Repository Purpose

DecoderSwap-Transfer is a standalone research repo extracted from the TactiCall
autoresearch worktree. The artifact supports a falsification protocol for
measuring whether team coordination is represented in learned score maps or
supplied by external assignment decoders.

## Runtime Boundary

The repo has no runtime dependency on TactiCall, Google Research Football,
Swift/macOS code, Node clients, or remote Vessl infrastructure. The supported
local boundary is:

```text
research/team_transfer code
  -> retained JSON/CSV campaign artifacts
  -> analysis scripts
  -> paper tables/figures
  -> paper and OpenReview packages
```

## Required Evidence Loop

1. Run scoped tests with `make test`.
2. Regenerate retained analysis with `make analyze-retained` when paper numbers
   or tables are touched.
3. Build the relevant paper with `make paper` or `make paper-iclr`.
4. Run `make secret-scan`.
5. Regenerate and verify checksums with `make manifest` and
   `make manifest-check`.

If any step fails, report the exact command, exit state, and relevant output.

## Research Claim Boundary

The current evidence supports a decoder-reliance diagnostic and a narrow
low-data sequential transfer stress-test signal. It does not establish
general-purpose multi-agent coordination, online MARL, football transfer,
language grounding, or transport normalization as a universally superior
architecture.

## Anonymous Submission Mode

`paper_iclr/` is the anonymous ICLR submission candidate. Do not enable
`\iclrfinalcopy`, add author names, add acknowledgements, or insert private
repository/host references without explicit human instruction. `paper/` remains
the named preprint source.
