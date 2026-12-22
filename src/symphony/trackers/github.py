"""GitHub Issues tracker adapter.

Maps one repository's issues onto Symphony states:

* An open issue's state comes from its labels. `tracker.github.state_labels`
  names the label for a state; any state not listed uses its own name,
  lowercased (`Todo` -> `todo`, `In Progress` -> `in progress`).
* A closed issue is `completed_state` when closed as completed, and
  `not_planned_state` when closed as not planned or as a duplicate.
* Only issues carrying every `required_labels` label are visible, so people
  opt issues in (for example `agent`) and the rest of the backlog is left
  alone. Removing that label from a running issue stops its worker.
* `priority_labels` map labels to priorities (lower runs first).
* GitHub's issue dependencies ("blocked by") become blockers; a blocker
  counts as finished once it is closed.
* Notes are issue comments.

Identifiers are `<identifier_prefix>-<number>` (`GH-12`); `Issue.id` is the
issue number. Every method also accepts `GH-12`, `#12` or `12`.

REST endpoints (https://docs.github.com/en/rest/issues):
- GET   /repos/{owner}/{repo}/issues                    list, page-numbered
- GET   /repos/{owner}/{repo}/issues/{number}
- PATCH /repos/{owner}/{repo}/issues/{number}           labels, state, state_reason
- GET   /repos/{owner}/{repo}/issues/{number}/comments
- POST  /repos/{owner}/{repo}/issues/{number}/comments
- GET   /repos/{owner}/{repo}/issues/{number}/dependencies/blocked_by
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Iterable

import httpx

from ..errors import (
    ConfigValidationError,
    GitHubApiRequestError,
    GitHubApiStatusError,
    GitHubUnknownPayload,
    GitHubUnknownState,
)
from ..issue import (
    BlockerRef,
    Issue,
    normalize_labels,
    normalize_state,
    parse_iso_timestamp,
)
from ..logging import get_logger
from ..workflow import TrackerConfig
from ._retry import send_with_retry


API_VERSION = "2022-11-28"
PAGE_SIZE = 100
MAX_PAGES = 10
_NUMBER_RE = re.compile(r"(\d+)$")
# A blocker that is still open: not a configured state, so never terminal.
OPEN_BLOCKER_STATE = "Open"
log = get_logger()


def issue_number(value: str | int | None) -> int:
    """`GH-12`, `#12`, `12` or 12 -> 12."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    match = _NUMBER_RE.search((value or "").strip()) if isinstance(value, str) else None
    if match is None:
        raise GitHubUnknownPayload("not a GitHub issue reference", value=value)
    return int(match.group(1))


class GitHubIssuesClient:
    """GitHub Issues adapter exposing the TrackerClient operations.

    Synchronous, like the other adapters; the orchestrator runs it in an
    executor.
    """

    def __init__(self, tracker: TrackerConfig, http_client: httpx.Client | None = None) -> None:
        self._tracker = tracker
        self._settings = tracker.github
        owner, _, repo = (tracker.project_slug or "").partition("/")
        if not owner or not repo or "/" in repo:
            raise ConfigValidationError(
                "tracker.project_slug must be owner/repo for tracker.kind=github",
                value=tracker.project_slug,
            )
        self._repo_path = f"/repos/{owner}/{repo}"
        self._owns_client = http_client is None
        if http_client is None:
            self._client = httpx.Client(
                base_url=(tracker.endpoint or "").rstrip("/"),
                timeout=tracker.network_timeout_seconds,
                headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {tracker.api_key}",
                    "X-GitHub-Api-Version": API_VERSION,
                    "User-Agent": "symphony-reference/0.1",
                },
            )
        else:
            self._client = http_client
        self._dependencies_supported = True

        settings = self._settings
        self._completed = normalize_state(settings.completed_state)
        self._not_planned = normalize_state(settings.not_planned_state)
        states = [*tracker.active_states, *tracker.terminal_states]
        self._canonical: dict[str, str] = {normalize_state(s): s for s in states}
        self._canonical.setdefault(self._completed, settings.completed_state)
        self._canonical.setdefault(self._not_planned, settings.not_planned_state)
        # Lane order decides which state wins if an issue carries two labels.
        self._state_label: dict[str, str] = {}
        for state in states:
            key = normalize_state(state)
            if key in (self._completed, self._not_planned) or key in self._state_label:
                continue
            self._state_label[key] = settings.state_labels.get(key, key)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "GitHubIssuesClient":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    @property
    def state_labels(self) -> dict[str, str]:
        """Each open-issue state (canonical name) and its label."""
        return {self._canonical[key]: label for key, label in self._state_label.items()}

    # ------------------------------------------------------------------
    # TrackerClient
    # ------------------------------------------------------------------

    def fetch_candidate_issues(self) -> list[Issue]:
        active = {normalize_state(s) for s in self._tracker.active_states}
        issues = [
            self._normalize(node)
            for node in self._list_issues(state="open")
        ]
        candidates = [issue for issue in issues if normalize_state(issue.state) in active]
        return [self._with_blockers(issue) for issue in candidates]

    def fetch_issues_by_states(self, state_names: Iterable[str]) -> list[Issue]:
        wanted = {normalize_state(s) for s in state_names if s}
        if not wanted:
            return []
        nodes: list[dict[str, Any]] = []
        if wanted - {self._completed, self._not_planned}:
            nodes.extend(self._list_issues(state="open"))
        if wanted & {self._completed, self._not_planned}:
            nodes.extend(self._list_issues(state="closed", sort="updated", direction="desc"))
        issues = [self._normalize(node, minimal=True) for node in nodes]
        return [issue for issue in issues if normalize_state(issue.state) in wanted]

    def fetch_issue_states_by_ids(self, ids: Iterable[str]) -> list[Issue]:
        out: list[Issue] = []
        for raw in ids:
            if not raw:
                continue
            node = self._get_issue(issue_number(raw), missing_ok=True)
            if node is not None:
                out.append(self._normalize(node, minimal=True))
        return out

    def fetch_issue_full_by_id(self, issue_id: str) -> Issue | None:
        if not issue_id:
            return None
        node = self._get_issue(issue_number(issue_id), missing_ok=True)
        if node is None:
            return None
        return self._with_blockers(self._normalize(node))

    def update_state(self, issue: Issue, target_state: str) -> None:
        """Move `issue` to `target_state`: swap its state label, or close or reopen it."""
        number = issue_number(issue.id or issue.identifier)
        target = normalize_state(target_state)
        node = self._get_issue(number)
        state_labels = set(self._state_label.values())
        kept = [
            name
            for name in self._label_names(node)
            if name.lower() not in state_labels
        ]
        payload: dict[str, Any]
        if target == self._completed:
            payload = {"state": "closed", "state_reason": "completed", "labels": kept}
        elif target == self._not_planned:
            payload = {"state": "closed", "state_reason": "not_planned", "labels": kept}
        elif target in self._state_label:
            payload = {"state": "open", "labels": [*kept, self._state_label[target]]}
            if node.get("state") == "closed":
                payload["state_reason"] = "reopened"
        else:
            raise GitHubUnknownState(
                "no label or close reason for this state",
                state=target_state,
                known=sorted(self._canonical.values()),
            )
        self._json_or_raise(
            self._request("PATCH", f"{self._repo_path}/issues/{number}", json=payload)
        )

    def append_note(self, issue: Issue, heading: str, body: str) -> None:
        """Add a comment, with `heading` as its title."""
        number = issue_number(issue.id or issue.identifier)
        text = f"### {heading}\n\n{body}" if heading else body
        self._json_or_raise(
            self._request(
                "POST",
                f"{self._repo_path}/issues/{number}/comments",
                json={"body": text},
            )
        )

    def fetch_comments(self, issue: Issue) -> list[dict[str, Any]]:
        """Comments, oldest first, as `{author, created_at, body}`."""
        number = issue_number(issue.id or issue.identifier)
        nodes = self._paginate(f"{self._repo_path}/issues/{number}/comments", {})
        return [
            {
                "author": (node.get("user") or {}).get("login") or "",
                "created_at": node.get("created_at") or "",
                "body": node.get("body") or "",
            }
            for node in nodes
        ]

    def check_repository(self) -> dict[str, Any]:
        """The repository, or an error if the token can't read it."""
        payload = self._json_or_raise(self._request("GET", self._repo_path))
        if not isinstance(payload, dict):
            raise GitHubUnknownPayload("repository payload is not an object")
        return payload

    def repository_labels(self) -> set[str]:
        """Names of the labels defined in the repository, lowercased."""
        nodes = self._paginate(f"{self._repo_path}/labels", {})
        return {str(node.get("name") or "").lower() for node in nodes}

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _label_names(node: dict[str, Any]) -> list[str]:
        out: list[str] = []
        for item in node.get("labels") or []:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                out.append(item["name"])
            elif isinstance(item, str):
                out.append(item)
        return out

    def _state_of(self, node: dict[str, Any], labels: tuple[str, ...], *, require: bool = True) -> str:
        if node.get("state") == "closed":
            reason = node.get("state_reason")
            if reason in ("not_planned", "duplicate"):
                return self._canonical[self._not_planned]
            return self._canonical[self._completed]
        if require and not all(label in labels for label in self._settings.required_labels):
            return ""
        for key, label in self._state_label.items():
            if label in labels:
                return self._canonical[key]
        return ""

    def _normalize(self, node: dict[str, Any], *, minimal: bool = False) -> Issue:
        number = node.get("number")
        if not isinstance(number, int):
            raise GitHubUnknownPayload("issue without a number")
        labels = normalize_labels(node.get("labels"))
        priorities = [
            value for label, value in self._settings.priority_labels.items() if label in labels
        ]
        return Issue(
            id=str(number),
            identifier=f"{self._settings.identifier_prefix}-{number}",
            title=node.get("title") or "",
            description=None if minimal else (node.get("body") or None),
            priority=min(priorities) if priorities else None,
            state=self._state_of(node, labels),
            url=node.get("html_url") or None,
            labels=labels,
            created_at=parse_iso_timestamp(node.get("created_at")),
            updated_at=parse_iso_timestamp(node.get("updated_at")),
        )

    def _with_blockers(self, issue: Issue) -> Issue:
        blockers = self._fetch_blockers(int(issue.id))
        if not blockers:
            return issue
        return replace(issue, blocked_by=blockers)

    def _fetch_blockers(self, number: int) -> tuple[BlockerRef, ...]:
        if not self._dependencies_supported:
            return ()
        path = f"{self._repo_path}/issues/{number}/dependencies/blocked_by"
        response = self._request("GET", path, params={"per_page": PAGE_SIZE})
        if response.status_code in (404, 410):
            # Issue dependencies aren't available here; stop asking.
            self._dependencies_supported = False
            log.info("github_issue_dependencies_unavailable", status=response.status_code)
            return ()
        if response.status_code >= 400:
            log.warning(
                "github_blockers_fetch_failed",
                issue=number,
                status=response.status_code,
            )
            return ()
        try:
            payload = response.json()
        except ValueError:
            return ()
        if not isinstance(payload, list):
            return ()
        out: list[BlockerRef] = []
        for node in payload:
            if not isinstance(node, dict) or not isinstance(node.get("number"), int):
                continue
            state = (
                self._state_of(node, normalize_labels(node.get("labels")), require=False)
                if node.get("state") == "closed"
                else OPEN_BLOCKER_STATE
            )
            out.append(
                BlockerRef(
                    id=str(node["number"]),
                    identifier=f"{self._settings.identifier_prefix}-{node['number']}",
                    state=state,
                )
            )
        return tuple(out)

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _list_issues(
        self, *, state: str, sort: str = "created", direction: str = "asc"
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"state": state, "sort": sort, "direction": direction}
        if self._settings.required_labels:
            params["labels"] = ",".join(self._settings.required_labels)
        nodes = self._paginate(f"{self._repo_path}/issues", params)
        # The issues endpoint also lists pull requests.
        return [node for node in nodes if "pull_request" not in node]

    def _paginate(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for page in range(1, MAX_PAGES + 1):
            response = self._request(
                "GET", path, params={**params, "per_page": PAGE_SIZE, "page": page}
            )
            payload = self._json_or_raise(response)
            if not isinstance(payload, list):
                raise GitHubUnknownPayload("expected a list", path=path)
            out.extend(node for node in payload if isinstance(node, dict))
            if len(payload) < PAGE_SIZE:
                break
        return out

    def _get_issue(self, number: int, *, missing_ok: bool = False) -> dict[str, Any] | Any:
        response = self._request("GET", f"{self._repo_path}/issues/{number}")
        if missing_ok and response.status_code in (404, 410):
            return None
        payload = self._json_or_raise(response)
        if not isinstance(payload, dict) or "pull_request" in payload:
            if missing_ok:
                return None
            raise GitHubUnknownPayload("not an issue", number=number)
        return payload

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> httpx.Response:
        try:
            return send_with_retry(
                lambda: self._client.request(method, path, params=params, json=json)
            )
        except httpx.HTTPError as exc:
            raise GitHubApiRequestError(
                "transport failure", method=method, path=path, error=str(exc)
            ) from exc

    @staticmethod
    def _json_or_raise(response: httpx.Response) -> Any:
        if response.status_code >= 400:
            raise GitHubApiStatusError(
                "non-2xx response",
                status=response.status_code,
                body_preview=response.text[:200],
            )
        try:
            return response.json()
        except ValueError as exc:
            raise GitHubUnknownPayload("invalid JSON in response") from exc
