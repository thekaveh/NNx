"""The commit-message guard refuses attribution footers and passes ordinary prose."""

from __future__ import annotations

import pytest

from scripts.check_commit_trailers import main, offending_lines


@pytest.mark.parametrize(
    "line",
    [
        "Co-Authored-By: Someone <someone@example.com>",
        "co-authored-by: someone <someone@example.com>",
        "Claude-Session: https://claude.ai/code/session_example",
        "🤖 Generated with [Claude Code](https://claude.com/claude-code)",
        "Generated with Claude Code",
        "see https://claude.ai/code/session_example",
    ],
)
def test_attribution_footers_are_offending(line):
    assert offending_lines(f"fix: a thing\n\nThe body.\n\n{line}\n") == [line]


def test_ordinary_prose_is_not_offending():
    message = "docs: say the file is generated with ruff, and co-authors are listed in AUTHORS\n"
    assert offending_lines(message) == []


def test_a_clean_message_passes(tmp_path):
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_text("feat: a thing\n\nThe body explains why.\n", encoding="utf-8")
    assert main([str(message)]) == 0


def test_a_footer_fails_and_names_the_line(tmp_path, capsys):
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_text("feat: a thing\n\nCo-Authored-By: a <b@c.d>\n", encoding="utf-8")
    assert main([str(message)]) == 1
    assert "Co-Authored-By: a <b@c.d>" in capsys.readouterr().err


def test_no_file_is_a_usage_error():
    assert main([]) == 2
