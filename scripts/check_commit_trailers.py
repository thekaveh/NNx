"""Reject attribution trailers in commit messages.

The commit-msg hook in .pre-commit-config.yaml passes the message file to this
script. A commit that carries a co-author, session or generated-with footer is
refused, so the history on develop and main stays free of them.

Git runs the hook before it cleans the message up. After an editor session the
file still holds git's comment lines and, with ``git commit -v``, the staged
diff below the scissors line. Git records neither, so the guard skips both. A
message given with ``-m`` or ``-F`` is recorded as it stands, comment lines
included, so every line of it is checked.

Usage: python scripts/check_commit_trailers.py <commit-message-file>...
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

_PATTERNS = (
    re.compile(r"^\s*co-authored-by:", re.IGNORECASE),
    re.compile(r"^\s*claude-session:", re.IGNORECASE),
    re.compile(r"generated with \[?claude code", re.IGNORECASE),
    re.compile(r"claude\.ai/code", re.IGNORECASE),
)
# Git writes "<comment character> " + this above the diff that `git commit -v` shows, and cuts the message there.
_SCISSORS = "------------------------ >8 ------------------------"


def offending_lines(message: str) -> list[str]:
    """The lines of ``message`` that carry an attribution footer."""
    return [line for line in message.splitlines() if any(pattern.search(line) for pattern in _PATTERNS)]


def _comment_prefix() -> str:
    """Git's comment prefix here: ``core.commentChar`` or its other name ``core.commentString`` (git 2.45),
    whichever is set last, else git's default ``#``."""
    try:
        done = subprocess.run(
            ["git", "config", "-z", "--get-regexp", r"^core\.comment(char|string)$"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:  # no git on PATH: the script is being run by hand
        return "#"
    # -z ends each "key\nvalue" with NUL, so the value keeps a trailing space, which is part of the prefix
    value = done.stdout.rstrip("\0").rpartition("\0")[2].partition("\n")[2]
    # "auto" lets git choose per message; "#" is its first choice
    return value if value and value != "auto" else "#"


def _message_body(text: str, comment: str) -> str:
    """The lines of an edited message file that git records: those above the scissors line that are not comments."""
    kept: list[str] = []
    for line in text.splitlines():
        if line == f"{comment} {_SCISSORS}":
            break
        if not line.startswith(comment):
            kept.append(line)
    return "\n".join(kept)


def main(argv: list[str] | None = None) -> int:
    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        print("usage: check_commit_trailers.py <commit-message-file>...", file=sys.stderr)
        return 2
    # Git sets GIT_EDITOR=: for its hooks when it opened no editor (-m, -F, --no-edit); it then records the file
    # as it stands. After an editor session it drops the comment lines and the verbose diff.
    edited = os.environ.get("GIT_EDITOR") != ":"
    comment = _comment_prefix() if edited else ""
    status = 0
    for name in paths:
        text = Path(name).read_text(encoding="utf-8")
        lines = offending_lines(_message_body(text, comment) if edited else text)
        if lines:
            print(f"{name}: remove these attribution lines before committing:", file=sys.stderr)
            for line in lines:
                print(f"  {line.strip()}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
