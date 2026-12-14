"""Removing old audio to free space: only transcribed, month-old audio goes, and the meeting stays listed.

Run with: python -m unittest discover -s tests
"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import library  # noqa: E402

DAY = 86400


class StorageCleanup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        dirs = {k: root / k for k in ("RECORDINGS", "TRANSCRIPTS", "LLM_INBOX", "LLM_PROCESSED", "LLM_SUMMARIES",
                                      "LLM_COMPARE", "LLM_LABELS", "LLM_SPEAKERS")}
        for d in dirs.values():
            d.mkdir()
        patches = [mock.patch.object(library, k, d) for k, d in dirs.items()]
        patches.append(mock.patch.object(library, "INDEX", root / "library.json"))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)
        now = time.time()
        self.add("old.wav", now - 40 * DAY, transcript=True, summary=True)
        self.add("old-untranscribed.wav", now - 40 * DAY)
        self.add("new.wav", now - 5 * DAY, transcript=True)

    def add(self, name, mtime, transcript=False, summary=False):
        p = library.RECORDINGS / name
        p.write_bytes(b"\0" * 1000)
        os.utime(p, (mtime, mtime))
        if transcript:
            (library.TRANSCRIPTS / f"{name}.medium.en.json").write_text(json.dumps(
                {"lines": [{"start": 0, "end": 1, "speaker": "SPEAKER_00", "text": "hello there"}],
                 "stats": {"duration": 1, "speakers": 1}}))
        if summary:
            (library.LLM_SUMMARIES / f"{name}.md").write_text("# Summary\n")
            (library.LLM_SUMMARIES / f"{name}.json").write_text(json.dumps({"title": "Old meeting"}))

    def test_only_transcribed_month_old_audio_is_offered(self):
        self.assertEqual([c["name"] for c in library.cleanup_candidates()], ["old.wav"])
        self.assertEqual(library.cleanup_candidates(60), [])

    def test_removing_audio_keeps_the_meeting(self):
        recorded = (library.RECORDINGS / "old.wav").stat().st_mtime
        self.assertEqual(library.remove_audio(["old.wav"]), 1000)
        self.assertFalse((library.RECORDINGS / "old.wav").exists())
        it = next(i for i in library.items() if i["name"] == "old.wav")
        self.assertFalse(it["audio"])
        self.assertTrue(it["summary"])
        self.assertEqual(it["title"], "Old meeting")
        self.assertAlmostEqual(library.recorded_at("old.wav").timestamp(), recorded, delta=1)
        self.assertTrue(library.name_taken("old.wav"))
        self.assertIn("old.wav", library.search("hello"))
        self.assertEqual(library.cleanup_candidates(), [])
        self.assertEqual(library.storage()["freed"], {"meetings": 1, "bytes": 1000})
        # rename and permanent delete still work without audio
        new = library.rename("old.wav", "renamed")
        self.assertEqual(new, "renamed.wav")
        self.assertTrue((library.TRANSCRIPTS / "renamed.wav.medium.en.json").is_file())
        library.delete([new], permanent=True)
        self.assertNotIn(new, [i["name"] for i in library.items()])
        self.assertFalse(library.name_taken(new))

    def test_refuses_what_does_not_qualify(self):
        for name in ("new.wav", "old-untranscribed.wav", "missing.wav"):
            with self.assertRaises(library.LibraryError):
                library.remove_audio(["old.wav", name])
            self.assertTrue((library.RECORDINGS / "old.wav").is_file())  # all or nothing

    def test_keep_protects_audio(self):
        library.set_keep_audio(["old.wav"], True)
        self.assertTrue(library.cleanup_candidates()[0]["keep"])
        with self.assertRaises(library.LibraryError):
            library.remove_audio(["old.wav"])
        library.set_keep_audio(["old.wav"], False)
        self.assertEqual(library.remove_audio(["old.wav"]), 1000)

    def test_storage_counts_by_kind(self):
        s = library.storage()
        self.assertEqual(s["kinds"]["audio"]["bytes"], 3000)
        self.assertEqual(s["kinds"]["transcripts"]["files"], 2)
        self.assertEqual(s["kinds"]["summaries"]["files"], 2)


if __name__ == "__main__":
    unittest.main()
