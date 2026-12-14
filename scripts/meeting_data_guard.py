"""Claude Code hook: AI assistants read meeting data only through the stt-lab MCP server.

The MCP server's guardrails hold back what must not leave this Mac (amounts, deal terms, remarks about
people; see share_filter.py). Reading the files directly would skip them, so this PreToolUse hook
(.claude/settings.json) refuses Read, Grep, Glob, Edit, Write and Bash calls that touch meeting data:

  recordings/  out/  llm/  registry/  library.json  logs/observe-scan.json  and the index database (psql)

Allowed: the bundled demo files (recordings/sample-*, out/ui/sample-*) and llm/ledger.md (a work log
without meeting content). Codex has no such hook; AGENTS.md gives it the same rule.

Input: the hook's JSON on stdin. Output: a "deny" decision with the reason, or nothing (allowed).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# folders only as paths ("llm/", "./llm"), so a commit message saying "recordings" is not a hit
PROTECTED = r"(?:recordings|out|llm|registry)/|(?<=\./)(?:recordings|out|llm|registry)\b|library\.json|logs/observe-scan\.json"
ALLOWED = re.compile(r"(?:recordings|out/ui)/sample-[^\s'\"]*|llm/ledger\.md")
# a protected path, relative ("llm/x", "./llm") or under this repo's absolute path. Not after another "/":
# "/api/llm/status" is an app URL and "other-repo/llm/x" is not this repo's data.
PATH = re.compile(rf"(?:(?<![\w./-])(?:\./)?|{re.escape(str(ROOT))}/)({PROTECTED})[^\s'\";|&)]*")
DB = re.compile(r"\bpsql\b|\bpg_dump\b")

REASON = ("stt-lab rule: meeting data (audio, transcripts, summaries, labels, registry, index) is read only "
          "through the stt-lab MCP tools (list_meetings, get_meeting, get_transcript, search, action_items, "
          "registry), so the guardrails can hold back what must not leave this Mac. Blocked: {what}. Work on "
          "code with the bundled samples (recordings/sample-*, out/ui/sample-*), or ask the user to look at "
          "the data in the app.")


def hits(text, base=None):
    """Protected paths named in `text` (a command or a path), minus the allowed ones."""
    if base is not None:  # a tool's path argument: make it relative to the repo when it is inside it
        p = Path(text if Path(text).is_absolute() else Path(base) / text).resolve()
        try:
            text = str(p.relative_to(ROOT.resolve())) + "/"  # "out" (a folder) reads as a path
        except ValueError:
            return []
    found = [m.group(0).rstrip("/") for m in PATH.finditer(text)]
    return [f for f in found if not ALLOWED.fullmatch(f.removeprefix(str(ROOT) + "/").removeprefix("./"))]


def check(event):
    tool, inp = event.get("tool_name", ""), event.get("tool_input") or {}
    cwd = event.get("cwd") or str(ROOT)
    if tool == "Bash":
        cmd = inp.get("command", "")
        bad = hits(cmd)
        if DB.search(cmd):
            bad.append("the index database")
        return bad
    bad = []
    for key in ("file_path", "path", "notebook_path"):
        if inp.get(key):
            bad += hits(inp[key], cwd)
    if tool == "Glob" and inp.get("pattern"):
        base = inp.get("path") or cwd
        bad += hits(str(Path(base) / inp["pattern"]), cwd)
    if tool == "Grep" and inp.get("glob"):
        bad += hits(inp["glob"])
    return bad


def main():
    try:
        event = json.load(sys.stdin)
    except ValueError:
        return
    bad = check(event)
    if bad:
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse", "permissionDecision": "deny",
            "permissionDecisionReason": REASON.format(what=", ".join(sorted(set(bad))))}}))


if __name__ == "__main__":
    main()
