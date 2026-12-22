"""The web board on a GitHub Issues tracker (`tracker.kind: github`).

The board and inbox list the repository's agent issues, move them between
lanes and send review feedback as comments. Issues are created and edited on
GitHub, and Done comes from merging the pull request. Drives `build_app`
against an in-memory GitHub.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator, cast

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from symphony.orchestrator import Orchestrator
from symphony.server import build_app
from symphony.webapi import issue_routes
from symphony.workflow import WorkflowState, build_service_config, load_workflow
from tests.test_tracker_github import WORKFLOW, FakeGitHub, _client
from tests.test_webapi import _StubOrchestrator

GITHUB_WORKFLOW = WORKFLOW.replace("identifier_prefix: PRJ", "identifier_prefix: GH").replace(
    "agent:\n", "preview:\n  enabled: false\n  note: Comes with the kind cluster.\nagent:\n", 1
)


@pytest.fixture
def gh() -> FakeGitHub:
    fake = FakeGitHub()
    fake.add(1, ["Agent", "todo"], body="Do the thing.")
    fake.add(2, ["Agent", "In Review", "priority: high"], body="### Why\n\nBecause.")
    fake.add(3, ["Agent"], state="closed", reason="completed")
    fake.add(4, ["todo"])  # not labelled for the agent: never listed
    fake.comments[2] = [
        {"user": {"login": "agent"}, "created_at": "2026-12-22T10:00:00Z", "body": "### Plan\n\nDo it."}
    ]
    return fake


@pytest_asyncio.fixture()
async def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gh: FakeGitHub
) -> AsyncIterator[TestClient]:
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    (tmp_path / "WORKFLOW.md").write_text(GITHUB_WORKFLOW, encoding="utf-8")
    monkeypatch.setattr(
        issue_routes, "build_tracker_client", lambda cfg: _client(gh, cfg.tracker)
    )
    state = WorkflowState(tmp_path / "WORKFLOW.md")
    cfg, err = state.reload()
    assert err is None and cfg is not None
    stub = _StubOrchestrator(state)
    app = build_app(cast(Orchestrator, stub))
    cli = TestClient(TestServer(app))
    await cli.start_server()
    cli.stub = stub  # type: ignore[attr-defined]
    try:
        yield cli
    finally:
        await cli.close()


def _listings(gh: FakeGitHub) -> int:
    return sum(
        1 for r in gh.requests if r.method == "GET" and r.url.path == "/repos/acme/app/issues"
    )


async def test_board_lists_agent_issues_with_move_only_capabilities(
    client: TestClient,
) -> None:
    payload = await (await client.get("/api/v1/board")).json()
    board = payload["board"]
    assert board["tracker_kind"] == "github"
    assert board["read_only"] is False
    assert board["editable"] is False
    assert board["approve_on_board"] is False
    assert board["new_issue_url"] == "https://github.com/acme/app/issues/new/choose"
    cards = {card["identifier"]: card for card in payload["issues"]}
    assert set(cards) == {"GH-1", "GH-2", "GH-3"}
    assert cards["GH-1"]["state"] == "Todo"
    assert cards["GH-2"]["state"] == "Human Review"
    assert cards["GH-2"]["priority"] == 1
    assert cards["GH-3"]["state"] == "Done"
    assert cards["GH-2"]["url"] == "https://github.com/acme/app/issues/2"


async def test_board_reuses_one_listing_between_polls(
    client: TestClient, gh: FakeGitHub
) -> None:
    await client.get("/api/v1/board")
    first = _listings(gh)
    await client.get("/api/v1/board")
    await client.get("/api/v1/board")
    assert first > 0
    assert _listings(gh) == first


async def test_board_drops_file_board_only_attention(
    client: TestClient, gh: FakeGitHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    def attention(issue: Any) -> dict[str, Any] | None:
        kind = "blocked_recovery_available" if issue.identifier == "GH-1" else "paused"
        return {"kind": kind, "label": kind, "message": "", "severity": "info", "due_at": None}

    monkeypatch.setattr(client.stub, "issue_attention", attention)  # type: ignore[attr-defined]
    cards = {c["identifier"]: c for c in (await (await client.get("/api/v1/board")).json())["issues"]}
    assert cards["GH-1"]["attention"] is None
    assert cards["GH-2"]["attention"]["kind"] == "paused"


async def test_issue_detail_has_body_comments_and_link(client: TestClient) -> None:
    resp = await client.get("/api/v1/issues/GH-2")
    assert resp.status == 200
    detail = await resp.json()
    assert detail["description"] == "### Why\n\nBecause."
    assert detail["url"] == "https://github.com/acme/app/issues/2"
    assert detail["comments"] == [
        {"author": "agent", "created_at": "2026-12-22T10:00:00Z", "body": "### Plan\n\nDo it."}
    ]
    assert detail["frontmatter"] == {}
    missing = await client.get("/api/v1/issues/GH-99")
    assert missing.status == 404


async def test_send_back_posts_feedback_before_the_move(
    client: TestClient, gh: FakeGitHub
) -> None:
    await client.get("/api/v1/board")  # fills the listing cache
    resp = await client.patch(
        "/api/v1/issues/GH-2", json={"state": "Todo", "feedback": "Rename the helper."}
    )
    assert resp.status == 200
    assert (await resp.json())["updated"] == ["feedback", "state"]
    assert gh.comments[2][-1]["body"] == "### Review feedback\n\nRename the helper."
    labels = [label["name"] for label in gh.issues[2]["labels"]]
    assert "todo" in labels and "In Review" not in labels
    writes = [r for r in gh.requests if r.method in ("POST", "PATCH")]
    assert [r.method for r in writes] == ["POST", "PATCH"]
    # The move shows on the next poll, not after the cache would expire.
    cards = {c["identifier"]: c for c in (await (await client.get("/api/v1/board")).json())["issues"]}
    assert cards["GH-2"]["state"] == "Todo"


async def test_patch_refuses_edits_that_belong_on_github(
    client: TestClient, gh: FakeGitHub
) -> None:
    resp = await client.patch("/api/v1/issues/GH-1", json={"state": "Verify", "title": "x"})
    assert resp.status == 400
    assert (await resp.json())["error"]["code"] == "edit_in_tracker"
    assert not [r for r in gh.requests if r.method in ("POST", "PATCH")]
    empty = await client.patch("/api/v1/issues/GH-1", json={})
    assert empty.status == 400


async def test_patch_refuses_moving_a_running_issue(
    client: TestClient, gh: FakeGitHub
) -> None:
    client.stub.running_identifiers["GH-1"] = "1"  # type: ignore[attr-defined]
    resp = await client.patch("/api/v1/issues/GH-1", json={"state": "Blocked"})
    assert resp.status == 409
    assert not [r for r in gh.requests if r.method in ("POST", "PATCH")]


async def test_patch_unknown_issue_and_blank_feedback(client: TestClient) -> None:
    assert (await client.patch("/api/v1/issues/GH-99", json={"state": "Todo"})).status == 404
    blank = await client.patch("/api/v1/issues/GH-2", json={"feedback": "  "})
    assert blank.status == 400


async def test_creating_issues_stays_on_github(client: TestClient) -> None:
    resp = await client.post("/api/v1/issues", json={"title": "new", "state": "Todo"})
    assert resp.status == 400


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        (None, "https://github.com/acme/app/issues/new/choose"),
        ("https://ghe.example/api/v3", "https://ghe.example/acme/app/issues/new/choose"),
        ("https://proxy.example", None),
    ],
)
def test_new_issue_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: str | None, expected: str | None
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    text = GITHUB_WORKFLOW
    if endpoint:
        text = text.replace("  kind: github\n", f"  kind: github\n  endpoint: {endpoint}\n")
    (tmp_path / "WORKFLOW.md").write_text(text, encoding="utf-8")
    cfg = build_service_config(load_workflow(tmp_path / "WORKFLOW.md"))
    assert issue_routes._new_issue_url(cfg) == expected


async def test_preview_page_says_why_there_is_no_preview(client: TestClient) -> None:
    payload = await (await client.get("/api/v1/preview")).json()
    assert payload["configured"] is False
    assert payload["note"] == "Comes with the kind cluster."
    workflow = await (await client.get("/api/v1/workflow")).json()
    assert workflow["preview"]["note"] == "Comes with the kind cluster."
