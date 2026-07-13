# Evidence-Gated Paper Harness

This harness standardizes the workflow used to produce and review
DecoderSwap-Transfer without treating LLM prose as evidence.

## Pipeline

```text
goal and claim boundary
  -> unknown-space sampling
  -> literature / experiment / baseline task
  -> retained evidence
  -> claim-evidence gate
  -> venue compliance gate
  -> Fable 5 adversarial review
  -> evidence-supported rewrite
  -> PDF and source validation
```

Unknowns are sampled by:

```text
impact * uncertainty * falsifiability / cost
```

This deliberately samples questions the current team may not know to ask. The
sampler proposes work; it never upgrades a claim. A claim changes only when a
retained artifact satisfies its evidence requirement.

## Commands

```bash
python3 -m paper_harness.harness sample --count 6
python3 -m paper_harness.harness prompts --apply-edits
python3 -m paper_harness.harness review --apply-edits
make paper-iclr
python3 -m paper_harness.harness validate
```

`review` defaults to `claude-fable-5` with `xhigh` effort. Use `--dry-run` to
inspect the command without calling the model.

## Venue updates

`venue_iclr.json` intentionally separates conference policy from research
content. It uses the latest public ICLR 2026 rules as a preparation baseline
for ICLR 2027. Replace the policy file and official template when ICLR 2027
publishes its own requirements; do not silently assume they are unchanged.
