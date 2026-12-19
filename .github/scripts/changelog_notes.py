#!/usr/bin/env python3
"""Extract the release notes for a single version from CHANGELOG.md."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def extract_notes(changelog: str, version: str) -> str:
    clean_version = version.removeprefix("v")
    if not clean_version:
        raise ValueError("version must not be empty")

    heading_re = re.compile(
        rf"^## \[?v?{re.escape(clean_version)}\]?"
        r"(?:\((?P<url>[^)]+)\))?"
        r"(?:\s+-\s+.*)?\s*$"
    )
    next_section_re = re.compile(r"^##\s+")

    lines = changelog.splitlines()
    start_idx: int | None = None
    compare_url: str | None = None

    for idx, line in enumerate(lines):
        match = heading_re.match(line)
        if match:
            start_idx = idx + 1
            compare_url = match.group("url")
            break

    if start_idx is None:
        raise ValueError(f"no CHANGELOG section found for version {clean_version}")

    body_lines: list[str] = []
    for line in lines[start_idx:]:
        if next_section_re.match(line):
            break
        body_lines.append(line)

    body = "\n".join(body_lines).strip()
    if not body:
        raise ValueError(f"CHANGELOG section for version {clean_version} is empty")

    if compare_url:
        return f"{body}\n\n**Full Changelog**: {compare_url}\n"
    return f"{body}\n"


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: changelog_notes.py <changelog-path> <version>", file=sys.stderr)
        return 1
    path = Path(argv[1])
    version = argv[2]
    try:
        notes = extract_notes(path.read_text(encoding="utf-8"), version)
    except Exception as exc:
        print(f"changelog_notes: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
