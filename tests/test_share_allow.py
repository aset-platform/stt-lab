"""'Not a leak': an item you clear is never restricted again, whatever the patterns or the model say.

Run with: python -m unittest discover -s tests
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import share_filter  # noqa: E402

TEXT = "Use a smaller model (Haiku/Sonet 4.6) for initial routing tests and observability checks."
MONEY = "The client's budget is $450,000 for the year."


class AllowList(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, value in (("ALLOWED", root / "allowed.json"), ("CACHE", root / "guard")):
            p = mock.patch.object(share_filter, name, value)
            p.start()
            self.addCleanup(p.stop)
        (root / "guard").mkdir()
        # the model flags both items; no real LLM call is made
        p = mock.patch.object(share_filter, "_ask", lambda cfg, model, name, texts: {i: "deal" for i in range(len(texts))})
        p.start()
        self.addCleanup(p.stop)
        for target in ("summarise.config", "share_filter.enabled"):
            p = mock.patch(target, return_value={"model": "m"} if "config" in target else True)
            p.start()
            self.addCleanup(p.stop)

    def test_cleared_item_is_shareable_other_items_are_not(self):
        self.assertEqual(share_filter.screen("m.wav", [TEXT, MONEY], log=lambda *_: None)[0], "deal")
        share_filter.allow("m.wav", TEXT, "deal")
        self.assertEqual(share_filter.screen("m.wav", [TEXT, MONEY], log=lambda *_: None),
                         [None, share_filter.screen("m.wav", [MONEY], log=lambda *_: None)[0]])
        self.assertIsNotNone(share_filter.screen("m.wav", [MONEY], log=lambda *_: None)[0])

    def test_clearing_is_per_meeting(self):
        share_filter.allow("m.wav", TEXT, "deal")
        self.assertEqual(share_filter.screen("other.wav", [TEXT], log=lambda *_: None), ["deal"])

    def test_bulk_clear_covers_every_item_in_one_write(self):
        other = "Prasanjit reports to Satya and will own the endpoint setup."
        keys = share_filter.allow_many([("m.wav", TEXT, "deal"), ("m.wav", other, "personal"), ("n.wav", MONEY, "deal")])
        self.assertEqual(len(keys), 3)
        self.assertEqual(share_filter.screen("m.wav", [TEXT, other], log=lambda *_: None), [None, None])
        self.assertEqual(share_filter.screen("n.wav", [MONEY], log=lambda *_: None), [None])
        self.assertEqual(set(share_filter.allowed()), {"m.wav", "n.wav"})
        self.assertEqual(share_filter.allowed("m.wav")[keys[1]]["was"], "personal")

    def test_cleared_pattern_hit_is_shareable(self):
        share_filter.allow("m.wav", MONEY, "pattern:money")
        self.assertEqual(share_filter.screen("m.wav", [MONEY], log=lambda *_: None), [None])


if __name__ == "__main__":
    unittest.main()
