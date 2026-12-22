"""GitHub Issues adapter, driven against an in-memory GitHub via `httpx.MockTransport`.

Covers label -> state mapping, required labels, priorities, blockers from
issue dependencies, label swaps, closing and reopening, comments, the
`tracker.github` config block, preflight, `symphony ticket` and the doctor
check.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from symphony.cli import doctor
from symphony.cli import ticket as ticket_cli
from symphony.errors import (
    ConfigValidationError,
    GitHubApiStatusError,
    GitHubUnknownState,
    MissingTrackerApiKey,
    MissingTrackerProjectSlug,
)
from symphony.issue import Issue
from symphony.trackers import build_tracker_client
from symphony.trackers.github import GitHubIssuesClient, issue_number
from symphony.workflow import (
    GitHubTrackerSettings,
    TrackerConfig,
    build_service_config,
    load_workflow,
    validate_for_dispatch,
)

REPO = "acme/app"


class FakeGitHub:
    """Just enough of the REST API for the adapter."""

    def __init__(self) -> None:
        self.issues: dict[int, dict[str, Any]] = {}
        self.comments: dict[int, list[dict[str, Any]]] = {}
        self.blocked_by: dict[int, list[int]] = {}
        self.labels: set[str] = set()
        self.dependencies_status = 200
        self.requests: list[httpx.Request] = []

    def add(
        self,
        number: int,
        labels: list[str],
        *,
        state: str = "open",
        reason: str | None = None,
        body: str = "",
        pull_request: bool = False,
    ) -> None:
        node: dict[str, Any] = {
            "number": number,
            "title": f"Issue {number}",
            "body": body,
            "state": state,
            "state_reason": reason,
            "labels": [{"name": name} for name in labels],
            "html_url": f"https://github.com/{REPO}/issues/{number}",
            "created_at": f"2026-12-{number:02d}T00:00:00Z",
            "updated_at": f"2026-12-{number:02d}T01:00:00Z",
        }
        if pull_request:
            node["pull_request"] = {"url": "x"}
        self.issues[number] = node

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        assert request.headers["Authorization"] == "Bearer tok"
        if path == f"/repos/{REPO}":
            return httpx.Response(200, json={"full_name": REPO})
        if path == f"/repos/{REPO}/labels":
            return httpx.Response(200, json=[{"name": n} for n in sorted(self.labels)])
        if path == f"/repos/{REPO}/issues":
            params = request.url.params
            wanted = [s for s in params.get("labels", "").split(",") if s]
            state = params.get("state", "open")
            items = [
                node
                for node in self.issues.values()
                if node["state"] == state
                and all(w in [label["name"].lower() for label in node["labels"]] for w in wanted)
            ]
            page, per_page = int(params.get("page", 1)), int(params.get("per_page", 30))
            return httpx.Response(200, json=items[(page - 1) * per_page : page * per_page])
        match = re.fullmatch(rf"/repos/{REPO}/issues/(\d+)(/.*)?", path)
        if match is None:
            return httpx.Response(404, json={"message": "Not Found"})
        number, rest = int(match.group(1)), match.group(2) or ""
        if number not in self.issues:
            return httpx.Response(404, json={"message": "Not Found"})
        node = self.issues[number]
        if rest == "" and request.method == "GET":
            return httpx.Response(200, json=node)
        if rest == "" and request.method == "PATCH":
            payload = json.loads(request.content)
            if "labels" in payload:
                node["labels"] = [{"name": name} for name in payload["labels"]]
            if "state" in payload:
                node["state"] = payload["state"]
            if "state_reason" in payload:
                node["state_reason"] = payload["state_reason"]
            return httpx.Response(200, json=node)
        if rest == "/comments" and request.method == "GET":
            return httpx.Response(200, json=self.comments.get(number, []))
        if rest == "/comments" and request.method == "POST":
            body = json.loads(request.content)["body"]
            self.comments.setdefault(number, []).append(
                {"user": {"login": "bot"}, "created_at": "2026-12-22T00:00:00Z", "body": body}
            )
            return httpx.Response(201, json={"body": body})
        if rest == "/dependencies/blocked_by":
            if self.dependencies_status != 200:
                return httpx.Response(self.dependencies_status, json={"message": "Not Found"})
            return httpx.Response(
                200, json=[self.issues[n] for n in self.blocked_by.get(number, [])]
            )
        return httpx.Response(404, json={"message": "Not Found"})


def _tracker(**github: Any) -> TrackerConfig:
    settings = {
        "required_labels": ("agent",),
        "state_labels": {"human review": "in review"},
        "priority_labels": {"priority: high": 1, "priority: low": 3},
        **github,
    }
    return TrackerConfig(
        kind="github",
        endpoint="https://api.github.test",
        api_key="tok",
        project_slug=REPO,
        active_states=("Todo", "In Progress", "Verify"),
        terminal_states=("Human Review", "Blocked", "Done", "Cancelled"),
        github=GitHubTrackerSettings(**settings),
    )


@pytest.fixture
def gh() -> FakeGitHub:
    return FakeGitHub()


def _client(gh: FakeGitHub, tracker: TrackerConfig | None = None) -> GitHubIssuesClient:
    transport = httpx.MockTransport(gh.handler)
    http = httpx.Client(
        base_url="https://api.github.test",
        transport=transport,
        headers={"Authorization": "Bearer tok"},
    )
    return GitHubIssuesClient(tracker or _tracker(), http_client=http)


def test_issue_number_accepts_identifier_hash_and_digits() -> None:
    assert issue_number("GH-12") == 12
    assert issue_number("#12") == 12
    assert issue_number("12") == 12
    assert issue_number(12) == 12


def test_candidates_need_the_required_label_and_an_active_state_label(gh: FakeGitHub) -> None:
    gh.add(1, ["agent", "todo", "priority: high"], body="spec")
    gh.add(2, ["agent", "in progress"])
    gh.add(3, ["todo"])  # not opted in
    gh.add(4, ["agent", "in review"])  # terminal, not a candidate
    gh.add(5, ["agent"])  # opted in, no state yet
    gh.add(6, ["agent", "todo"], pull_request=True)  # PRs are not issues
    issues = _client(gh).fetch_candidate_issues()
    assert [(i.identifier, i.state) for i in issues] == [("GH-1", "Todo"), ("GH-2", "In Progress")]
    first = issues[0]
    assert first.id == "1"
    assert first.description == "spec"
    assert first.priority == 1
    assert first.url == f"https://github.com/{REPO}/issues/1"
    assert first.labels == ("agent", "todo", "priority: high")


def test_lane_order_decides_between_two_state_labels(gh: FakeGitHub) -> None:
    gh.add(1, ["agent", "verify", "todo"])
    [issue] = _client(gh).fetch_candidate_issues()
    assert issue.state == "Todo"


def test_closed_issues_map_to_done_or_cancelled(gh: FakeGitHub) -> None:
    gh.add(1, ["agent"], state="closed", reason="completed")
    gh.add(2, ["agent"], state="closed", reason="not_planned")
    gh.add(3, ["agent"], state="closed", reason="duplicate")
    gh.add(4, ["agent"], state="closed", reason=None)
    gh.add(5, ["agent", "todo"])
    client = _client(gh)
    by_state = {i.identifier: i.state for i in client.fetch_issues_by_states(["Done", "Cancelled"])}
    assert by_state == {"GH-1": "Done", "GH-2": "Cancelled", "GH-3": "Cancelled", "GH-4": "Done"}
    assert [i.identifier for i in client.fetch_issues_by_states(["Todo"])] == ["GH-5"]
    assert client.fetch_issues_by_states([]) == []


def test_states_by_ids_and_full_fetch(gh: FakeGitHub) -> None:
    gh.add(7, ["agent", "verify"], body="body")
    client = _client(gh)
    [minimal] = client.fetch_issue_states_by_ids(["7", "GH-99"])
    assert (minimal.identifier, minimal.state, minimal.description) == ("GH-7", "Verify", None)
    full = client.fetch_issue_full_by_id("GH-7")
    assert full is not None and full.description == "body"
    assert client.fetch_issue_full_by_id("GH-99") is None


def test_removing_the_required_label_takes_the_issue_out_of_play(gh: FakeGitHub) -> None:
    gh.add(1, ["in progress"])
    [issue] = _client(gh).fetch_issue_states_by_ids(["1"])
    assert issue.state == ""


def test_blockers_come_from_issue_dependencies(gh: FakeGitHub) -> None:
    gh.add(1, ["agent", "todo"])
    gh.add(2, ["in progress"])
    gh.add(3, [], state="closed", reason="completed")
    gh.blocked_by[1] = [2, 3]
    [issue] = _client(gh).fetch_candidate_issues()
    assert [(b.identifier, b.state) for b in issue.blocked_by] == [("GH-2", "Open"), ("GH-3", "Done")]


def test_missing_dependencies_api_is_asked_once(gh: FakeGitHub) -> None:
    gh.add(1, ["agent", "todo"])
    gh.add(2, ["agent", "todo"])
    gh.dependencies_status = 404
    issues = _client(gh).fetch_candidate_issues()
    assert all(i.blocked_by == () for i in issues)
    calls = [r for r in gh.requests if r.url.path.endswith("/dependencies/blocked_by")]
    assert len(calls) == 1


def test_update_state_swaps_state_labels_and_keeps_the_rest(gh: FakeGitHub) -> None:
    gh.add(1, ["agent", "todo", "priority: high"])
    client = _client(gh)
    issue = client.fetch_issue_full_by_id("1")
    assert issue is not None
    client.update_state(issue, "Human Review")
    assert [label["name"] for label in gh.issues[1]["labels"]] == ["agent", "priority: high", "in review"]
    assert gh.issues[1]["state"] == "open"


def test_update_state_closes_and_reopens(gh: FakeGitHub) -> None:
    gh.add(1, ["agent", "in review"])
    client = _client(gh)
    issue = Issue(id="1", identifier="GH-1", title="", description=None, priority=None, state="Human Review")
    client.update_state(issue, "Cancelled")
    assert (gh.issues[1]["state"], gh.issues[1]["state_reason"]) == ("closed", "not_planned")
    assert [label["name"] for label in gh.issues[1]["labels"]] == ["agent"]
    client.update_state(issue, "todo")
    assert (gh.issues[1]["state"], gh.issues[1]["state_reason"]) == ("open", "reopened")
    assert [label["name"] for label in gh.issues[1]["labels"]] == ["agent", "todo"]
    client.update_state(issue, "Done")
    assert (gh.issues[1]["state"], gh.issues[1]["state_reason"]) == ("closed", "completed")


def test_update_state_rejects_unknown_states(gh: FakeGitHub) -> None:
    gh.add(1, ["agent", "todo"])
    issue = Issue(id="1", identifier="GH-1", title="", description=None, priority=None, state="Todo")
    with pytest.raises(GitHubUnknownState):
        _client(gh).update_state(issue, "Archive")


def test_notes_are_comments_with_a_heading(gh: FakeGitHub) -> None:
    gh.add(1, ["agent", "todo"])
    client = _client(gh)
    issue = Issue(id="1", identifier="GH-1", title="", description=None, priority=None, state="Todo")
    client.append_note(issue, "Verify Failure", "exit 1")
    assert gh.comments[1][0]["body"] == "### Verify Failure\n\nexit 1"
    assert client.fetch_comments(issue) == [
        {"author": "bot", "created_at": "2026-12-22T00:00:00Z", "body": "### Verify Failure\n\nexit 1"}
    ]


def test_api_errors_raise(gh: FakeGitHub) -> None:
    issue = Issue(id="404", identifier="GH-404", title="", description=None, priority=None, state="Todo")
    with pytest.raises(GitHubApiStatusError):
        _client(gh).update_state(issue, "Verify")


def test_project_slug_must_be_owner_repo() -> None:
    with pytest.raises(ConfigValidationError):
        GitHubIssuesClient(replace(_tracker(), project_slug="acme"))


# --- config, preflight, factory -------------------------------------------------

WORKFLOW = """---
tracker:
  kind: github
  project_slug: acme/app
  active_states: [Todo, In Progress, Verify]
  terminal_states: [Human Review, Blocked, Done, Cancelled]
  github:
    required_labels: [Agent]
    state_labels:
      Human Review: In Review
    priority_labels:
      "priority: high": 1
    identifier_prefix: PRJ
agent:
  kind: claude
---
Work on {{ issue.identifier }}.
"""


def _write_workflow(tmp_path: Path, text: str = WORKFLOW) -> Path:
    path = tmp_path / "WORKFLOW.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_config_block_defaults_and_normalization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "from-env")
    cfg = build_service_config(load_workflow(_write_workflow(tmp_path)))
    tracker = cfg.tracker
    assert tracker.endpoint == "https://api.github.com"
    assert tracker.api_key == "from-env"
    assert tracker.archive_after_days == 0
    assert tracker.github.required_labels == ("agent",)
    assert tracker.github.state_labels == {"human review": "in review"}
    assert tracker.github.priority_labels == {"priority: high": 1}
    assert tracker.github.identifier_prefix == "PRJ"
    validate_for_dispatch(cfg)
    client = build_tracker_client(cfg)
    assert isinstance(client, GitHubIssuesClient)
    assert client.state_labels == {
        "Todo": "todo",
        "In Progress": "in progress",
        "Verify": "verify",
        "Human Review": "in review",
        "Blocked": "blocked",
    }
    client.close()


def test_standard_defaults_leave_a_github_tracker_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "from-env")
    text = "---\ndefaults: standard\n" + WORKFLOW.removeprefix("---\n")
    cfg = build_service_config(load_workflow(_write_workflow(tmp_path, text)))
    assert cfg.tracker.archive_after_days == 0
    assert list(cfg.tracker.terminal_states) == ["Human Review", "Blocked", "Done", "Cancelled"]
    assert cfg.hooks.after_create  # the other standard defaults still apply


@pytest.mark.parametrize(
    "block",
    [
        "    required_labels: agent\n",
        "    state_labels: [todo]\n",
        "    priority_labels:\n      high: first\n",
        "    identifier_prefix: 9X\n",
    ],
)
def test_config_block_rejects_bad_values(tmp_path: Path, block: str) -> None:
    text = WORKFLOW.split("  github:\n")[0] + "  github:\n" + block + "agent:\n  kind: claude\n---\nx\n"
    with pytest.raises(ConfigValidationError):
        build_service_config(load_workflow(_write_workflow(tmp_path, text)))


def test_preflight_needs_token_and_owner_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    cfg = build_service_config(load_workflow(_write_workflow(tmp_path)))
    with pytest.raises(MissingTrackerApiKey):
        validate_for_dispatch(cfg)
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    cfg = build_service_config(load_workflow(_write_workflow(tmp_path, WORKFLOW.replace("acme/app", "acme"))))
    with pytest.raises(MissingTrackerProjectSlug):
        validate_for_dispatch(cfg)


# --- symphony ticket ---------------------------------------------------------------


@pytest.fixture
def ticket_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gh: FakeGitHub) -> Path:
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    workflow = _write_workflow(tmp_path, WORKFLOW.replace("identifier_prefix: PRJ", "identifier_prefix: GH"))
    monkeypatch.setenv("SYMPHONY_WORKFLOW_DIR", str(tmp_path))

    def fake_build(cfg: Any) -> GitHubIssuesClient:
        return _client(gh, cfg.tracker)

    monkeypatch.setattr(ticket_cli, "build_tracker_client", fake_build)
    return workflow


def test_ticket_mv_moves_by_identifier(ticket_env: Path, gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(3, ["agent", "in progress"])
    assert ticket_cli.main(["mv", "GH-3", "verify"]) == 0
    assert [label["name"] for label in gh.issues[3]["labels"]] == ["agent", "verify"]
    assert "GH-3: In Progress -> Verify" in capsys.readouterr().out


def test_ticket_mv_rejects_unknown_state(ticket_env: Path, gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(3, ["agent", "todo"])
    assert ticket_cli.main(["mv", "GH-3", "Shipping"]) == 2
    assert "unknown state" in capsys.readouterr().err


def test_ticket_note_and_show(ticket_env: Path, gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(3, ["agent", "todo"], body="Do the thing.")
    assert ticket_cli.main(["note", "GH-3", "--heading", "Plan", "--body", "step 1"]) == 0
    capsys.readouterr()
    assert ticket_cli.main(["show", "#3"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("GH-3  [Todo]  Issue 3")
    assert "Do the thing." in out
    assert "### Plan\n\nstep 1" in out


def test_ticket_unknown_id(ticket_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert ticket_cli.main(["show", "GH-404"]) == 1
    assert "no ticket GH-404" in capsys.readouterr().err


def test_ticket_works_on_a_file_board(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    board = tmp_path / "kanban"
    board.mkdir()
    (board / "T-1.md").write_text("---\nid: T-1\ntitle: One\nstate: Todo\n---\nbody\n", encoding="utf-8")
    workflow = tmp_path / "WORKFLOW.md"
    workflow.write_text(
        "---\ntracker:\n  kind: file\n  board_root: ./kanban\n"
        "  active_states: [Todo, In Progress]\n  terminal_states: [Done]\n---\nx\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("SYMPHONY_WORKFLOW_DIR", raising=False)
    assert ticket_cli.main(["--workflow", str(workflow), "mv", "T-1", "In Progress"]) == 0
    assert "state: In Progress" in (board / "T-1.md").read_text(encoding="utf-8")


# --- doctor ------------------------------------------------------------------------


def _doctor_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    return build_service_config(load_workflow(_write_workflow(tmp_path)))


def test_doctor_reports_missing_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gh: FakeGitHub) -> None:
    cfg = _doctor_cfg(tmp_path, monkeypatch)
    gh.labels = {"agent", "todo"}
    http = httpx.Client(base_url="https://api.github.test", transport=httpx.MockTransport(gh.handler), headers={"Authorization": "Bearer tok"})
    result = doctor.check_github_tracker(cfg, http_client=http)
    assert result.status == "warn"
    assert "in progress" in result.message and "priority: high" in result.message


def test_doctor_passes_when_labels_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gh: FakeGitHub) -> None:
    cfg = _doctor_cfg(tmp_path, monkeypatch)
    gh.labels = {"agent", "todo", "in progress", "verify", "in review", "blocked", "priority: high"}
    http = httpx.Client(base_url="https://api.github.test", transport=httpx.MockTransport(gh.handler), headers={"Authorization": "Bearer tok"})
    result = doctor.check_github_tracker(cfg, http_client=http)
    assert result.status == "pass", result.message


def test_doctor_fails_without_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    cfg = build_service_config(load_workflow(_write_workflow(tmp_path)))
    assert doctor.check_tracker(cfg).status == "fail"
