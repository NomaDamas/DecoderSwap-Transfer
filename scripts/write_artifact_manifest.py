#!/usr/bin/env python3
"""Write or verify SHA256 checksums for the standalone artifact."""

from __future__ import annotations

import argparse
import hashlib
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

SKIP_NAMES = {
    ".DS_Store",
    "ARTIFACT_MANIFEST.sha256",
}

LATEX_TRANSIENT_SUFFIXES = {
    ".aux",
    ".bbl",
    ".bcf",
    ".blg",
    ".fls",
    ".fdb_latexmk",
    ".log",
    ".out",
    ".run.xml",
    ".synctex.gz",
    ".toc",
}


def should_skip(rel: Path) -> bool:
    if rel.name in SKIP_NAMES:
        return True
    if any(part in SKIP_DIRS for part in rel.parts):
        return True
    if rel.parts and rel.parts[0] in {"paper", "paper_iclr"}:
        name = rel.name
        return any(name.endswith(suffix) for suffix in LATEX_TRANSIENT_SUFFIXES)
    return rel.suffix == ".pyc"


def iter_artifact_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if not should_skip(rel):
            yield rel, path


def render_manifest(root: Path) -> str:
    lines = []
    for rel, path in iter_artifact_files(root):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel.as_posix()}")
    return "\n".join(lines) + "\n"


def check_manifest(root: Path, manifest: Path) -> tuple[bool, str]:
    expected = manifest.read_text(encoding="utf-8")
    observed = render_manifest(root)
    if expected == observed:
        return True, "manifest ok"
    return False, "manifest mismatch; rerun make manifest"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    if args.output and args.check:
        parser.error("--output and --check are mutually exclusive")
    if args.output:
        args.output.write_text(render_manifest(root), encoding="utf-8")
        print(args.output)
        return 0
    if args.check:
        ok, message = check_manifest(root, args.check)
        print(message)
        return 0 if ok else 1
    print(render_manifest(root), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
