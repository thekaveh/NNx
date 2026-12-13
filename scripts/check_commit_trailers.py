"""Reject attribution trailers in commit messages.

The commit-msg hook in .pre-commit-config.yaml passes the message file to this
script. A commit that carries a co-author, session or generated-with footer is
refused, so the history on develop and main stays free of them.

Usage: python scripts/check_commit_trailers.py <commit-message-file>...
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_PATTERNS = (
    re.compile(r"^\s*co-authored-by:", re.IGNORECASE),
    re.compile(r"^\s*claude-session:", re.IGNORECASE),
    re.compile(r"generated with \[?claude code", re.IGNORECASE),
    re.compile(r"claude\.ai/code", re.IGNORECASE),
)


def offending_lines(message: str) -> list[str]:
    """The lines of ``message`` that carry an attribution footer."""
    return [line for line in message.splitlines() if any(pattern.search(line) for pattern in _PATTERNS)]


def main(argv: list[str] | None = None) -> int:
    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        print("usage: check_commit_trailers.py <commit-message-file>...", file=sys.stderr)
        return 2
    status = 0
    for name in paths:
        lines = offending_lines(Path(name).read_text(encoding="utf-8"))
        if lines:
            print(f"{name}: remove these attribution lines before committing:", file=sys.stderr)
            for line in lines:
                print(f"  {line.strip()}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
