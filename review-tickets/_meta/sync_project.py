#!/usr/bin/env python3
"""Bring a GitHub Projects board into full sync with a repository's issues, using the GitHub CLI.

Run it where `gh auth status` shows an account with the `project` scope (`gh auth refresh -s project`):

    python3 review-tickets/_meta/sync_project.py                       # dry run: show what is out of sync
    python3 review-tickets/_meta/sync_project.py --yes                 # apply it
    python3 review-tickets/_meta/sync_project.py --project 3 --yes     # pick the board by number

"In sync" means:
  1. Every issue of the repository (open and closed) is an item on the board.
  2. The board's single-select Status field matches the issue state:
     - A closed issue is "Done".
     - A reopened issue that still shows "Done" moves back to "Todo".
     - An open issue with no Status gets "Todo".
     - Any other status you set on an open issue (e.g. "In Progress") is kept.
  3. Board items whose issue no longer exists in the repository are listed. With --archive-stale they are archived.
     Items from other repositories, draft issues and pull requests are reported but never touched.

Options:
  --scope review       Limit step 1 to the issues labelled "review: 2026-11-27".
  --status-field, --todo, --done   Map onto your board's own field and option names if they differ.
  --no-status          Skip step 2.

Nothing is ever deleted. Without --yes, nothing is changed.
"""
import argparse
import json
import subprocess
import sys

REVIEW_LABEL = "review: 2026-11-27"


def gh_json(*args):
    out = subprocess.run(["gh", *args], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"gh {' '.join(args[:3])} … failed:\n{out.stderr.strip()}")
    return json.loads(out.stdout or "null")


def gh(*args):
    out = subprocess.run(["gh", *args], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"gh {' '.join(args[:3])} … failed:\n{out.stderr.strip()}")
    return out.stdout


def pick_project(projects, number, title):
    if number is not None:
        found = [p for p in projects if p["number"] == number]
    elif title:
        found = [p for p in projects if p["title"].lower() == title.lower()]
    else:
        found = [p for p in projects if not p.get("closed")]
    if len(found) != 1:
        listing = "\n".join(f"  #{p['number']}  {p['title']}" for p in projects) or "  (none)"
        sys.exit(f"Choose the board with --project N or --title NAME. Boards of this owner:\n{listing}")
    return found[0]


def status_of(item, field_name):
    """`gh project item-list --format json` exposes field values under the lower-camel field name."""
    key = field_name[:1].lower() + field_name[1:].replace(" ", "")
    return item.get(key) or item.get(field_name.lower())


def plan(items, issues, repo, *, field_name, todo, done, with_status):
    """Pure planning step: what to add, which statuses to set, what is stale or foreign."""
    on_board = {}
    foreign = []
    for item in items:
        content = item.get("content") or {}
        if content.get("type") == "Issue" and content.get("repository", "").lower() == repo.lower():
            on_board[content["number"]] = item
        else:
            foreign.append(item)
    by_number = {issue["number"]: issue for issue in issues}
    add = [issue for number, issue in sorted(by_number.items()) if number not in on_board]
    set_status = []  # (issue, item-or-None, wanted)
    if with_status:
        for number, issue in sorted(by_number.items()):
            current = status_of(on_board[number], field_name) if number in on_board else None
            closed = issue["state"].upper() == "CLOSED"
            if closed and current != done:
                set_status.append((issue, on_board.get(number), done))
            elif not closed and (current is None or current == done):
                set_status.append((issue, on_board.get(number), todo))
    stale = [item for number, item in sorted(on_board.items()) if number not in by_number]
    return add, set_status, stale, foreign


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="thekaveh/NNx")
    ap.add_argument("--owner", default=None, help="project owner (default: the repository owner)")
    ap.add_argument("--project", type=int, default=None, help="project number")
    ap.add_argument("--title", default=None, help="project title, if no number is given")
    ap.add_argument("--scope", choices=("all", "review"), default="all")
    ap.add_argument("--status-field", default="Status")
    ap.add_argument("--todo", default="Todo")
    ap.add_argument("--done", default="Done")
    ap.add_argument("--no-status", action="store_true")
    ap.add_argument("--archive-stale", action="store_true")
    ap.add_argument("--yes", action="store_true", help="apply the changes (default: dry run)")
    args = ap.parse_args()
    owner = args.owner or args.repo.split("/")[0]

    projects = gh_json("project", "list", "--owner", owner, "--format", "json", "--limit", "100")["projects"]
    project = pick_project(projects, args.project, args.title)
    number = str(project["number"])
    items = gh_json("project", "item-list", number, "--owner", owner, "--format", "json", "--limit", "10000")["items"]
    fields = gh_json("project", "field-list", number, "--owner", owner, "--format", "json", "--limit", "100")["fields"]
    issue_args = ["issue", "list", "--repo", args.repo, "--state", "all", "--limit", "5000",
                  "--json", "number,url,state,title"]
    if args.scope == "review":
        issue_args += ["--label", REVIEW_LABEL]
    issues = gh_json(*issue_args)

    with_status = not args.no_status
    option_id = {}
    field = None
    if with_status:
        field = next((f for f in fields if f["name"] == args.status_field and f.get("options")), None)
        if field is None:
            print(f"No single-select field named {args.status_field!r}: statuses are left alone (see --status-field).")
            with_status = False
        else:
            option_id = {o["name"]: o["id"] for o in field["options"]}
            missing = [n for n in (args.todo, args.done) if n not in option_id]
            if missing:
                sys.exit(f"{args.status_field!r} has no option {missing}; it has {sorted(option_id)}. "
                         "Pass --todo / --done with your board's names.")

    add, set_status, stale, foreign = plan(items, issues, args.repo, field_name=args.status_field,
                                           todo=args.todo, done=args.done, with_status=with_status)
    print(f"Board #{number} {project['title']!r}: {len(items)} items; repository {args.repo}: {len(issues)} issues "
          f"({args.scope}).")
    print(f"  to add: {len(add)}   status to set: {len(set_status)}   stale on board: {len(stale)}   "
          f"other items (drafts, PRs, other repos): {len(foreign)}")
    for issue in add[:20]:
        print(f"    + #{issue['number']} {issue['title'][:80]}")
    if len(add) > 20:
        print(f"    … and {len(add) - 20} more")
    for item in stale:
        print(f"    ? stale item for #{item['content']['number']} (issue not found in {args.repo})")
    if not args.yes:
        print("Dry run: nothing changed. Rerun with --yes to apply.")
        return

    added_items = {}
    for issue in add:
        result = gh_json("project", "item-add", number, "--owner", owner, "--url", issue["url"], "--format", "json")
        added_items[issue["number"]] = result["id"]
        print(f"added #{issue['number']}")
    for issue, item, wanted in set_status:
        item_id = item["id"] if item else added_items.get(issue["number"])
        if item_id is None:
            continue
        gh("project", "item-edit", "--id", item_id, "--project-id", project["id"], "--field-id", field["id"],
           "--single-select-option-id", option_id[wanted])
        print(f"#{issue['number']} -> {wanted}")
    if args.archive_stale:
        for item in stale:
            gh("project", "item-archive", number, "--owner", owner, "--id", item["id"])
            print(f"archived stale item for #{item['content']['number']}")

    # Verify: re-read the board and re-plan; a full sync leaves nothing to do.
    items = gh_json("project", "item-list", number, "--owner", owner, "--format", "json", "--limit", "10000")["items"]
    add, set_status, stale, _ = plan(items, issues, args.repo, field_name=args.status_field,
                                     todo=args.todo, done=args.done, with_status=with_status)
    remaining_stale = 0 if args.archive_stale else len(stale)
    if add or set_status:
        sys.exit(f"Not in sync yet: {len(add)} still missing, {len(set_status)} statuses still off. Rerun with --yes.")
    print(f"In sync: every issue is on board #{number}" + (" with its Status set" if with_status else "")
          + (f"; {remaining_stale} stale item(s) left (use --archive-stale)." if remaining_stale else "."))


if __name__ == "__main__":
    main()
