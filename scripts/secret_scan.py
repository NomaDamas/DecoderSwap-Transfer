#!/usr/bin/env python3
"""Scan text files for obvious secrets and remote connection wrappers."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


SKIP_DIRS = {
    ".git",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
}

BINARY_SUFFIXES = {
    ".gz",
    ".pdf",
    ".png",
    ".pyc",
    ".zip",
}

SKIP_NAMES = {
    "secret_scan.py",
}

PATTERNS = [
    (
        "private_key_block",
        re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
    ),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{30,}\b")),
    ("openai_token", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
    (
        "secret_assignment",
        re.compile(
            r"(?i)\b(password|passwd|api[_-]?key|secret|token)\b"
            r"\s*[:=]\s*['\"]?[A-Za-z0-9_./+=:-]{16,}"
        ),
    ),
    ("ssh_identity_wrapper", re.compile(r"\bssh\s+-i\b|\brsync\b.*\bssh\b|\bSSH_KEY\b")),
    (
        "retired_vessl_endpoint",
        re.compile(r"betelgeuse\.cloud\.vessl\.ai|cloud\.vessl\.ai:\d{2,5}"),
    ),
]


def should_skip(path: Path) -> bool:
    if any(part in SKIP_DIRS for part in path.parts):
        return True
    if path.name in SKIP_NAMES:
        return True
    return path.suffix in BINARY_SUFFIXES


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and not should_skip(path.relative_to(root)):
            yield path


def scan(root: Path) -> dict:
    findings = []
    scanned = 0
    for path in iter_files(root):
        scanned += 1
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as error:
            findings.append(
                {
                    "path": str(path.relative_to(root)),
                    "line": 0,
                    "kind": "read_error",
                    "match": str(error),
                }
            )
            continue
        for line_no, line in enumerate(lines, start=1):
            for kind, pattern in PATTERNS:
                if pattern.search(line):
                    findings.append(
                        {
                            "path": str(path.relative_to(root)),
                            "line": line_no,
                            "kind": kind,
                            "match": line.strip()[:160],
                        }
                    )
    return {
        "status": "passed" if not findings else "failed",
        "files_scanned": scanned,
        "findings": findings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    payload = scan(args.root.resolve())
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.json:
        args.json.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
