"""split_transcript: every line of the meeting lands in exactly one part, in order.

Run with: python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import summarise  # noqa: E402

HEAD = "# Meeting\n\n# Transcript\n"


def transcript(minutes, step_s=30):
    """One line every `step_s` seconds for `minutes` minutes."""
    lines = []
    for s in range(0, minutes * 60 + 1, step_s):
        h, m, sec = s // 3600, s % 3600 // 60, s % 60
        lines.append(f"[{h:02d}:{m:02d}:{sec:02d}] Speaker A: line at {s}s")
    return HEAD + "\n".join(lines) + "\n", lines


def parts_of(minutes, chunk=10):
    text, lines = transcript(minutes)
    return summarise.split_transcript(text, chunk), lines


class SplitTranscript(unittest.TestCase):
    def assert_covers(self, parts, lines):
        got = [l for _, body, _, _ in parts for l in body.split("\n") if l]
        self.assertEqual(got, lines, "lines lost, repeated or out of order")
        starts = [p[2] for p in parts]
        self.assertEqual(len(starts), len(set(starts)), "two parts cover the same range")

    def test_short_meeting_is_one_part(self):
        parts, lines = parts_of(8)
        self.assertEqual(len(parts), 1)
        self.assert_covers(parts, lines)

    def test_two_parts_with_short_tail_merge_into_one(self):
        # 11 min: the 1-min tail joins the first part (this raised IndexError before the fix)
        parts, lines = parts_of(11)
        self.assertEqual(len(parts), 1)
        self.assert_covers(parts, lines)

    def test_short_tail_joins_the_part_before_it(self):
        # 41 min: 0-10, 10-20, 20-30, 30-41. The bug dropped 20-30 and repeated 30-41.
        parts, lines = parts_of(41)
        self.assertEqual(len(parts), 4)
        self.assertEqual([p[2] for p in parts], [0, 600, 1200, 1800])
        self.assertEqual(parts[-1][3], 41 * 60)
        self.assert_covers(parts, lines)

    def test_long_tail_stays_its_own_part(self):
        # 95 min: the 5-min last part is over a third of 10 min, so it stands alone
        parts, lines = parts_of(95)
        self.assertEqual(len(parts), 10)
        self.assert_covers(parts, lines)

    def test_90_minute_meeting_with_30s_tail(self):
        # 90.5 min: the 30 s tail joins part 9 (0-10, ..., 80-90.5)
        text, lines = transcript(90)
        text += "[01:30:30] Speaker A: last line\n"
        lines.append("[01:30:30] Speaker A: last line")
        parts = summarise.split_transcript(text, 10)
        self.assertEqual(len(parts), 9)
        self.assertEqual(parts[-1][3], 90 * 60 + 30)
        self.assert_covers(parts, lines)

    def test_many_lengths_never_lose_a_line(self):
        for minutes in range(1, 125):
            with self.subTest(minutes=minutes):
                parts, lines = parts_of(minutes)
                self.assert_covers(parts, lines)

    def test_chunking_off_returns_whole_transcript(self):
        text, _ = transcript(30)
        self.assertEqual(summarise.split_transcript(text, 0), [(text, "", 0, 0)])


if __name__ == "__main__":
    unittest.main()
