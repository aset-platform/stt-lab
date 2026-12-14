"""The Claude Code hook that keeps assistants on MCP: blocks meeting data, lets code work and app URLs through.

Run with: python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import meeting_data_guard as guard  # noqa: E402

ROOT = str(guard.ROOT)


def bash(cmd):
    return guard.check({"tool_name": "Bash", "tool_input": {"command": cmd}})


def read(path):
    return guard.check({"tool_name": "Read", "cwd": ROOT, "tool_input": {"file_path": path}})


class Guard(unittest.TestCase):
    def test_blocks_meeting_data(self):
        for cmd in ("cat llm/summaries/x.md", "ls ./llm", "grep -r foo out/ui", "cat library.json",
                    f"cat {ROOT}/registry/x.json", "head logs/observe-scan.json", "du -sh recordings/",
                    "docker exec db psql -c 'select 1'"):
            self.assertTrue(bash(cmd), cmd)
        for path in (f"{ROOT}/llm/guard/x.json", f"{ROOT}/library.json", "registry/x.json"):
            self.assertTrue(read(path), path)

    def test_allows_code_urls_and_samples(self):
        for cmd in ("curl -s localhost:8001/api/llm/status", "curl -s http://127.0.0.1:8001/api/llm/models",
                    "python3 -m unittest discover -s tests", "git diff library.py server.py",
                    'git commit -m "Keep recordings and llm out of reach"', "cat llm/ledger.md",
                    "ls recordings/sample-english-meeting.wav", "cat ../other-repo/llm/notes.md"):
            self.assertEqual(bash(cmd), [], cmd)
        for path in (f"{ROOT}/library.py", f"{ROOT}/llm/ledger.md", f"{ROOT}/out/ui/sample-hinglish-standup.wav.medium.en.txt"):
            self.assertEqual(read(path), [], path)


if __name__ == "__main__":
    unittest.main()
