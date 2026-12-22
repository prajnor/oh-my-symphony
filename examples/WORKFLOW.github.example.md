---
tracker:
  kind: github
  # The repository whose issues are the board.
  project_slug: your-org/your-repo
  # A token with Issues read and write on that repository (a fine-grained
  # token limited to it is enough). `$VAR` resolves at load time; omit the
  # key to use $GITHUB_TOKEN.
  api_key: $GITHUB_TOKEN
  active_states: [Todo, In Progress, Verify]
  terminal_states: [Human Review, Blocked, Done, Cancelled]
  github:
    # Only issues with every one of these labels are worked on.
    required_labels: [agent]
    # An open issue's state is a label: by default the state's name in lower
    # case (todo, in progress, verify, blocked). Rename any here.
    state_labels:
      Human Review: in review
    # Lower runs first; issues without one of these labels have no priority.
    priority_labels:
      "priority: high": 1
      "priority: medium": 2
      "priority: low": 3
    identifier_prefix: GH        # issue #12 is GH-12, branch symphony/GH-12
    completed_state: Done        # closed as completed
    not_planned_state: Cancelled # closed as not planned or duplicate

polling:
  interval_ms: 30000

workspace:
  root: ~/symphony_workspaces

agent:
  kind: claude
  max_concurrent_agents: 1
  auto_merge_on_done: false
  auto_merge_push_target: false
---

You are working on {{ issue.identifier }}: {{ issue.title }} ({{ issue.url }}).
Current state: {{ issue.state }}.

{{ issue.description }}

Read the whole issue, comments included, with `symphony ticket show {{ issue.identifier }}`.
Record your plan and findings with `symphony ticket note {{ issue.identifier }} --heading <title> --body-file -`,
and move the issue with `symphony ticket mv {{ issue.identifier }} <state>` when this stage's work is done.
