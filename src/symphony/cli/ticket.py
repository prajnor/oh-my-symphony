"""`symphony ticket` — read, move and annotate one ticket on any tracker.

Unlike `symphony board` (file tracker only), these commands go through the
configured tracker adapter (`build_tracker_client`), so an agent's prompts can
say `symphony ticket mv <ID> Verify` whether the board is Markdown files,
GitHub Issues, Linear or Jira.

    symphony ticket show GH-12
    symphony ticket mv GH-12 "In Progress"
    symphony ticket note GH-12 --heading Plan --body-file plan.md   # or - for stdin

The workflow defaults to `$SYMPHONY_WORKFLOW_DIR/WORKFLOW.md` (set for every
worker), then `./WORKFLOW.md`; `--workflow` overrides both.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from ..errors import SymphonyError
from ..issue import Issue, normalize_state
from ..logging import configure_logging
from ..trackers import build_tracker_client
from ..workflow import ServiceConfig, build_service_config, load_workflow


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="symphony ticket",
        description="Read, move and annotate one ticket on the configured tracker.",
    )
    parser.add_argument(
        "--workflow",
        help="path to WORKFLOW.md (default: $SYMPHONY_WORKFLOW_DIR/WORKFLOW.md, then ./WORKFLOW.md)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    show = sub.add_parser("show", help="print a ticket with its description and comments")
    show.add_argument("id")

    mv = sub.add_parser("mv", help="move a ticket to another state")
    mv.add_argument("id")
    mv.add_argument("state")

    note = sub.add_parser("note", help="add a note (a comment on hosted trackers)")
    note.add_argument("id")
    note.add_argument("--heading", required=True)
    body = note.add_mutually_exclusive_group(required=True)
    body.add_argument("--body")
    body.add_argument("--body-file", help="file with the note's Markdown, or - for stdin")
    return parser


def _workflow_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    workflow_dir = os.environ.get("SYMPHONY_WORKFLOW_DIR")
    if workflow_dir:
        return Path(workflow_dir) / "WORKFLOW.md"
    return Path("WORKFLOW.md")


def _canonical_state(cfg: ServiceConfig, raw: str) -> str | None:
    states = [*cfg.tracker.active_states, *cfg.tracker.terminal_states]
    if cfg.tracker.kind == "github":
        states += [cfg.tracker.github.completed_state, cfg.tracker.github.not_planned_state]
    for state in states:
        if normalize_state(state) == normalize_state(raw.strip()):
            return state
    return None


def _print_issue(issue: Issue, comments: list[Any]) -> None:
    print(f"{issue.identifier}  [{issue.state or 'no state'}]  {issue.title}")
    if issue.url:
        print(issue.url)
    if issue.labels:
        print("labels: " + ", ".join(issue.labels))
    if issue.blocked_by:
        blockers = ", ".join(f"{b.identifier} ({b.state})" for b in issue.blocked_by)
        print("blocked by: " + blockers)
    print()
    print((issue.description or "").rstrip() or "(no description)")
    for comment in comments:
        if not isinstance(comment, dict):
            continue
        author = comment.get("author") or "unknown"
        when = comment.get("created_at") or ""
        body = comment.get("body")
        if not isinstance(body, str):
            continue
        print()
        print(f"--- comment by {author} {when}".rstrip())
        print(body.rstrip())


def _read_body(args: argparse.Namespace) -> str:
    if args.body is not None:
        return args.body
    if args.body_file == "-":
        return sys.stdin.read()
    return Path(args.body_file).read_text(encoding="utf-8")


def main(argv: list[str]) -> int:
    args = _parser().parse_args(argv)
    configure_logging(os.environ.get("SYMPHONY_LOG_LEVEL", "WARNING"))
    path = _workflow_path(args.workflow)
    if not path.is_file():
        print(f"symphony ticket: no workflow at {path}", file=sys.stderr)
        return 2
    try:
        cfg = build_service_config(load_workflow(path))
        client = build_tracker_client(cfg)
    except SymphonyError as exc:
        print(f"symphony ticket: {exc}", file=sys.stderr)
        return 2

    try:
        issue = client.fetch_issue_full_by_id(args.id)
        if issue is None:
            print(f"symphony ticket: no ticket {args.id}", file=sys.stderr)
            return 1

        if args.command == "show":
            fetch_comments = getattr(client, "fetch_comments", None)
            comments = fetch_comments(issue) if callable(fetch_comments) else []
            _print_issue(issue, comments if isinstance(comments, list) else [])
            return 0

        if args.command == "mv":
            target = _canonical_state(cfg, args.state)
            if target is None:
                known = [*cfg.tracker.active_states, *cfg.tracker.terminal_states]
                print(
                    f"symphony ticket: unknown state {args.state!r}; one of: {', '.join(known)}",
                    file=sys.stderr,
                )
                return 2
            client.update_state(issue, target)
            print(f"{issue.identifier}: {issue.state or 'no state'} -> {target}")
            return 0

        body = _read_body(args).strip()
        if not body:
            print("symphony ticket: empty note", file=sys.stderr)
            return 2
        client.append_note(issue, args.heading.strip(), body)
        print(f"{issue.identifier}: added note {args.heading.strip()!r}")
        return 0
    except (SymphonyError, OSError) as exc:
        print(f"symphony ticket: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()
