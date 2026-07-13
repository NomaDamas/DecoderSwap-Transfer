#!/usr/bin/env python3
"""Venue-aware paper research harness with evidence-gated unknown sampling."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = ROOT / "paper_harness"
DEFAULT_VENUE = HARNESS_DIR / "venue_iclr.json"
DEFAULT_UNKNOWNS = HARNESS_DIR / "unknowns.json"


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str
    severity: str = "error"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def unknown_score(row: dict[str, Any]) -> float:
    numerator = (
        float(row["impact"])
        * float(row["uncertainty"])
        * float(row["falsifiability"])
    )
    return numerator / max(float(row["cost"]), 1.0)


def weighted_sample(
    rows: list[dict[str, Any]], count: int, seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    remaining = [dict(row) for row in rows]
    selected: list[dict[str, Any]] = []
    while remaining and len(selected) < count:
        weights = [unknown_score(row) for row in remaining]
        chosen = rng.choices(range(len(remaining)), weights=weights, k=1)[0]
        row = remaining.pop(chosen)
        row["priority_score"] = round(unknown_score(row), 3)
        selected.append(row)
    return selected


def write_run_artifact(kind: str, payload: dict[str, Any]) -> Path:
    run_dir = HARNESS_DIR / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = run_dir / f"{stamp}_{kind}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def command_sample(args: argparse.Namespace) -> int:
    rows = load_json(Path(args.unknowns))
    selected = weighted_sample(rows, args.count, args.seed)
    payload = {
        "kind": "unknown_sampling",
        "seed": args.seed,
        "count": len(selected),
        "selection_rule": "weighted without replacement by impact*uncertainty*falsifiability/cost",
        "selected": selected,
    }
    path = write_run_artifact("sample", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"artifact={path}")
    return 0


def collect_tex_text(paper_dir: Path) -> str:
    chunks = []
    for path in sorted(paper_dir.rglob("*.tex")):
        chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def strip_latex_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        lines.append(re.split(r"(?<!\\)%", line, maxsplit=1)[0])
    return "\n".join(lines)


def extract_pdf_text(pdf_path: Path) -> str:
    if not pdf_path.exists() or not shutil.which("pdftotext"):
        return ""
    result = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout


def pdf_pages(pdf_path: Path) -> int | None:
    if not pdf_path.exists() or not shutil.which("pdfinfo"):
        return None
    result = subprocess.run(
        ["pdfinfo", str(pdf_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    match = re.search(r"^Pages:\s+(\d+)", result.stdout, flags=re.MULTILINE)
    return int(match.group(1)) if match else None


def references_start_page(pdf_path: Path, pages: int | None) -> int | None:
    if pages is None or not shutil.which("pdftotext"):
        return None
    for page in range(1, pages + 1):
        result = subprocess.run(
            ["pdftotext", "-f", str(page), "-l", str(page), str(pdf_path), "-"],
            check=False,
            capture_output=True,
            text=True,
        )
        if re.search(r"(?m)^References\s*$", result.stdout):
            return page
    return None


def claim_checks(claim_matrix: Path) -> list[Check]:
    if not claim_matrix.exists():
        return [Check("claim_matrix", False, f"missing {claim_matrix}")]
    checks: list[Check] = []
    with claim_matrix.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            status = row.get("status", "").strip().lower()
            claim = row.get("claim", "unnamed claim")
            if status.startswith("unsupported"):
                checks.append(
                    Check(
                        f"unsupported_claim:{claim}",
                        False,
                        "claim must remain absent from title/abstract/conclusion",
                        "warning",
                    )
                )
    return checks


def validate_paper(paper_dir: Path, venue: dict[str, Any]) -> list[Check]:
    main = paper_dir / "main.tex"
    pdf = paper_dir / "main.pdf"
    log = paper_dir / "main.log"
    checks: list[Check] = [
        Check("main_tex", main.exists(), str(main)),
        Check("official_style", (paper_dir / "iclr2026_conference.sty").exists(), "ICLR official style file"),
    ]
    if not main.exists():
        return checks

    text = collect_tex_text(paper_dir)
    main_text = main.read_text(encoding="utf-8", errors="replace")
    active_main_text = strip_latex_comments(main_text)
    rendered_text = extract_pdf_text(pdf)
    generated_tables = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in sorted((paper_dir / "tables").glob("*.tex"))
    )
    lower = text.lower()
    checks.extend(
        [
            Check(
                "anonymous_submission",
                "minseongjin" not in lower
                and "developerminsing@gmail.com" not in lower
                and "\\iclrfinalcopy" not in active_main_text,
                "no author identity or enabled final-copy macro",
            ),
            Check(
                "no_placeholders",
                "tbd" not in generated_tables.lower()
                and "tbd" not in rendered_text.lower()
                and "results pending" not in rendered_text.lower(),
                "no unresolved placeholders in generated tables or rendered PDF",
            ),
            Check("reproducibility_statement", "reproducibility statement" in lower, "required review-facing statement present"),
            Check("ethics_statement", "ethics statement" in lower, "ethics analysis present"),
            Check("llm_disclosure", "large language model usage" in lower, "significant LLM role disclosed"),
            Check("claim_boundary", "claim boundary" in lower, "non-novel components and scope are explicit"),
        ]
    )

    pages = pdf_pages(pdf)
    ref_page = references_start_page(pdf, pages)
    limit = int(venue["submission"]["main_text_pages"])
    checks.append(Check("pdf_built", pages is not None, f"pages={pages}"))
    checks.append(
        Check(
            "main_page_limit",
            ref_page is not None and ref_page <= limit + 1,
            f"references_start_page={ref_page}, main_text_limit={limit}",
        )
    )

    if log.exists():
        log_text = log.read_text(encoding="utf-8", errors="replace")
        fatal_patterns = [
            "Undefined control sequence",
            "There were undefined references",
            "Citation `",
            "Overfull \\\\hbox",
        ]
        failures = [pattern for pattern in fatal_patterns if pattern in log_text]
        checks.append(Check("latex_log", not failures, f"fatal_patterns={failures}"))
    else:
        checks.append(Check("latex_log", False, "main.log missing"))

    checks.extend(claim_checks(ROOT / "reports" / "claim_evidence_matrix.csv"))
    return checks


def command_validate(args: argparse.Namespace) -> int:
    venue = load_json(Path(args.venue))
    checks = validate_paper(Path(args.paper_dir), venue)
    payload = {
        "kind": "paper_validation",
        "paper_dir": str(Path(args.paper_dir)),
        "passed": all(check.passed or check.severity == "warning" for check in checks),
        "checks": [check.__dict__ for check in checks],
    }
    path = write_run_artifact("validation", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"artifact={path}")
    return 0 if payload["passed"] else 1


def build_review_prompt(
    venue: dict[str, Any],
    selected: list[dict[str, Any]],
    apply_edits: bool,
) -> str:
    mode = "Directly edit paper_iclr/**, openreview_iclr/**, and reports/iclr/**." if apply_edits else "Review read-only and write the verdict to reports/iclr/fable_review.md."
    questions = "\n".join(f"- {item}" for item in venue["review_questions"])
    unknowns = "\n".join(
        f"- {row['id']}: {row['question']} Proposed evidence: {row['proposed_evidence']}"
        for row in selected
    )
    return f"""You are an adversarial ICLR area chair and senior research author.
Work in {ROOT}.
Use the official-policy summary in paper_harness/venue_iclr.json.
{mode}

Evaluate the paper against these ICLR questions:
{questions}

The harness sampled these high-value unknowns:
{unknowns}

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
"""


def command_prompts(args: argparse.Namespace) -> int:
    venue = load_json(Path(args.venue))
    unknowns = load_json(Path(args.unknowns))
    selected = sorted(unknowns, key=unknown_score, reverse=True)[: args.count]
    prompt = build_review_prompt(venue, selected, args.apply_edits)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(prompt, encoding="utf-8")
    print(output)
    return 0


def command_review(args: argparse.Namespace) -> int:
    prompt_path = Path(args.prompt)
    if not prompt_path.exists():
        raise SystemExit(f"missing prompt: {prompt_path}")
    model = args.model
    command = [
        "claude",
        "--print",
        "--model",
        model,
        "--effort",
        args.effort,
        "--permission-mode",
        "acceptEdits" if args.apply_edits else "plan",
        "--allowedTools",
        "Read,Edit,Write,Grep,Glob",
        "--add-dir",
        str(ROOT),
        "--",
        prompt_path.read_text(encoding="utf-8"),
    ]
    if args.dry_run:
        print(json.dumps(command[:-1] + ["<PROMPT>"], indent=2))
        return 0
    result = subprocess.run(command, cwd=ROOT, check=False, text=True, capture_output=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result.stdout + ("\nSTDERR:\n" + result.stderr if result.stderr else ""), encoding="utf-8")
    print(result.stdout)
    return result.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample", help="sample high-value unknowns")
    sample.add_argument("--unknowns", default=str(DEFAULT_UNKNOWNS))
    sample.add_argument("--count", type=int, default=5)
    sample.add_argument("--seed", type=int, default=20260713)
    sample.set_defaults(func=command_sample)

    validate = sub.add_parser("validate", help="validate paper and evidence gates")
    validate.add_argument("--venue", default=str(DEFAULT_VENUE))
    validate.add_argument("--paper-dir", default=str(ROOT / "paper_iclr"))
    validate.set_defaults(func=command_validate)

    prompts = sub.add_parser("prompts", help="generate an ICLR Fable review prompt")
    prompts.add_argument("--venue", default=str(DEFAULT_VENUE))
    prompts.add_argument("--unknowns", default=str(DEFAULT_UNKNOWNS))
    prompts.add_argument("--count", type=int, default=6)
    prompts.add_argument("--apply-edits", action="store_true")
    prompts.add_argument("--output", default=str(HARNESS_DIR / "prompts" / "iclr_fable_review.md"))
    prompts.set_defaults(func=command_prompts)

    review = sub.add_parser("review", help="run the generated prompt through Claude")
    review.add_argument("--prompt", default=str(HARNESS_DIR / "prompts" / "iclr_fable_review.md"))
    review.add_argument("--model", default="claude-fable-5")
    review.add_argument("--effort", default="xhigh")
    review.add_argument("--apply-edits", action="store_true")
    review.add_argument("--dry-run", action="store_true")
    review.add_argument("--output", default=str(ROOT / "reports" / "iclr" / "fable_review.md"))
    review.set_defaults(func=command_review)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
