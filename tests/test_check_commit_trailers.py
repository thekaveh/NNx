"""The commit-message guard refuses attribution footers and passes ordinary prose."""

from __future__ import annotations

import pytest

from tests._repo_files import repo_file

# Repository-only: the sdist ships tests/ but not scripts/, so a packager
# running its suite skips this module instead of failing collection.
repo_file("scripts", "check_commit_trailers.py")

from scripts.check_commit_trailers import main, offending_lines  # noqa: E402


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


# What git hands the hook after `git commit -v` (FIX-238): the typed subject and a typed comment note, git's
# comment block, the scissors line and the staged diff. Git records the subject only. The note and one diff line
# each hold a session link.
_EDITED = """\
test: cover the footer patterns

# note to self: the pull request body must not link claude.ai/code
# Please enter the commit message for your changes. Lines starting
# with '#' will be ignored, and an empty message aborts the commit.
#
# On branch develop
# Changes to be committed:
#\tmodified:   tests/test_check_commit_trailers.py
#
# ------------------------ >8 ------------------------
# Do not modify or remove the line above.
# Everything below it will be ignored.
diff --git a/tests/test_check_commit_trailers.py b/tests/test_check_commit_trailers.py
@@ -16,6 +16,7 @@
         "see https://claude.ai/code/session_example",
+        "claude-session: https://claude.ai/code/other",
     ],
 )
"""


@pytest.fixture(autouse=True)
def _an_editor_session_with_gits_defaults(monkeypatch):
    """Keep the developer's own git settings out of every test: an editor wrote the message file, and
    ``core.commentChar`` is ``#``. Git reads the ``GIT_CONFIG_*`` variables (since 2.31) above every config file."""
    monkeypatch.delenv("GIT_EDITOR", raising=False)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.commentChar")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "#")


def test_comments_and_the_verbose_diff_are_ignored(tmp_path, capsys):
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_text(_EDITED, encoding="utf-8")
    assert main([str(message)]) == 0
    assert capsys.readouterr().err == ""


def test_a_footer_above_the_scissors_line_is_still_refused(tmp_path, capsys):
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_text(_EDITED.replace("\n\n#", "\n\nCo-Authored-By: a <b@c.d>\n\n#", 1), encoding="utf-8")
    assert main([str(message)]) == 1
    assert "  Co-Authored-By: a <b@c.d>\n" in capsys.readouterr().err


def test_a_message_given_on_the_command_line_is_checked_in_full(tmp_path, monkeypatch, capsys):
    """With ``-m`` or ``-F`` git opens no editor, sets ``GIT_EDITOR=:`` for its hooks and records ``#`` lines."""
    monkeypatch.setenv("GIT_EDITOR", ":")
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_text("docs: a thing\n\n# see https://claude.ai/code/session_example\n", encoding="utf-8")
    assert main([str(message)]) == 1
    assert "  # see https://claude.ai/code/session_example\n" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("key", "comment"),
    [
        ("core.commentChar", ";"),
        ("core.commentString", ";"),
        ("core.commentString", "//"),
        ("core.commentString", "% "),  # git adds its own space after the one in the setting
    ],
)
def test_the_configured_comment_character_marks_the_comments_and_the_scissors_line(tmp_path, monkeypatch, key, comment):
    """``core.commentString`` is git's other name for ``core.commentChar`` (git 2.45); the last one set counts."""
    message = tmp_path / "COMMIT_EDITMSG"
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    monkeypatch.setenv("GIT_CONFIG_KEY_1", key)
    monkeypatch.setenv("GIT_CONFIG_VALUE_1", comment)
    edited = "\n".join(comment + line[1:] if line.startswith("#") else line for line in _EDITED.splitlines())
    message.write_text(edited + "\n", encoding="utf-8")
    assert main([str(message)]) == 0
    # with another comment character, git records a line that starts with "#"
    message.write_text("fix: a thing\n\n# see https://claude.ai/code/session_example\n", encoding="utf-8")
    assert main([str(message)]) == 1
    # "auto" lets git choose per message; the guard assumes git's first choice, "#"
    monkeypatch.setenv("GIT_CONFIG_VALUE_1", "auto")
    message.write_text(_EDITED, encoding="utf-8")
    assert main([str(message)]) == 0
