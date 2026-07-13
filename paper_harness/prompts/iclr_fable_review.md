You are an adversarial ICLR area chair and senior research author.
Work in the DecoderSwap-Transfer repository root.
Use the official-policy summary in paper_harness/venue_iclr.json.
Directly edit paper_iclr/**, openreview_iclr/**, and reports/iclr/**.

Evaluate the paper against these ICLR questions:
- What specific problem does the paper tackle?
- Is the approach well motivated and well placed in the literature?
- Do the experiments and analysis support every claim with scientific rigor?
- Does the work contribute new, relevant, and impactful knowledge to ICLR?

The harness sampled these high-value unknowns:
- real_world_solver_confounds: How often do published team-policy evaluations rely on a structured decoder that can repair collisions? Proposed evidence: Systematic literature sample with decoder taxonomy and claim-attribution audit.
- same_architecture_transfer: Is the Environment B transfer signal specific to source representation rather than architecture or capacity? Proposed evidence: Transfer a same-capacity Set encoder with frozen, shuffled, and fine-tuned controls.
- direct_coordination_metric: Can coordination attribution be measured without relying only on oracle-normalized utility? Proposed evidence: Add collision topology, mutual exclusion consistency, and agent-task counterfactual sensitivity.
- bias_mismatched_environment: Does decoder reliance persist when the benchmark oracle is not one-to-one assignment? Proposed evidence: Construct a many-to-one or temporal coordination task whose oracle does not match transport normalization.
- sample_efficiency: Does frozen transfer improve the learning curve rather than only one terminal checkpoint? Proposed evidence: Report return and completion at multiple downstream data budgets with paired seeds.
- seed_stability: Do the paired effects remain stable beyond five seeds? Proposed evidence: Increase to at least ten paired seeds and preregister confirmatory intervals.

Hard constraints:
- Do not fabricate experiments, citations, significance, or novelty.
- Every number must match retained JSON and generated tables.
- Keep the submission anonymous and use the official ICLR style.
- Main text must fit within 9 pages; references and appendix may follow.
- Preserve explicit negative results and claim boundaries.
- Treat Sinkhorn, Set Transformer, capability conditioning, hypernetworks,
  Hungarian matching, and decision-focused learning as prior art.
- The defensible novelty is DecoderSwap-Transfer as a falsification-oriented
  attribution protocol, if and only if the evidence supports that framing.
- Include reproducibility, ethics, and significant LLM-usage disclosure.

Return:
1. ICLR-style summary, strengths, weaknesses, questions, and accept/reject rationale.
2. A claim-by-claim evidence audit.
3. The highest-priority missing experiments, separating submission blockers
   from future work.
4. If editing is enabled, rewrite only where evidence supports improvement,
   then report every edited file.
