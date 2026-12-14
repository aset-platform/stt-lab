# Rules for AI assistants (Codex, Claude Code, others)

## Meeting data: only through the stt-lab MCP server

Read meetings, summaries, decisions, action items, transcripts, labels and people **only with the stt-lab
MCP tools** (`list_meetings`, `get_meeting`, `get_transcript`, `search`, `action_items`, `registry`,
`list_workspaces`). Its guardrails hold back what must not leave this Mac (money amounts and contract terms,
remarks about people's background, gossip); reading the files directly skips them.

Never open, list, grep, copy or print these, not even to debug:

- `recordings/` (audio), `out/` (transcripts), `llm/` (hand-off, summaries, labels, speaker names, screening
  verdicts, backups), `registry/` (client, project and people names), `library.json`,
  `logs/observe-scan.json`
- the index database (`psql`, `pg_dump`, or Python that queries it, such as `observe.restricted_items()`)

Allowed: the bundled demo files `recordings/sample-*` and `out/ui/sample-*` (use them to test code), and
`llm/ledger.md` (a work log). If a task needs real meeting content that the MCP tools don't return, ask the
user to look at it in the app instead.

Claude Code enforces this with a hook (`.claude/settings.json` runs `scripts/meeting_data_guard.py`).
Codex has no such hook, so this file is the rule.
