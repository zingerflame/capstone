import unittest

from sports_events.espn_tennis import context_at, prepare
from sports_events.selector_vlm import input_parts


class ESPNContextTest(unittest.TestCase):
    def setUp(self):
        self.match = {"id": "345", "status": {"type": {"completed": True}},
                      "competitors": [{"athlete": {"displayName": player},
                                       "linescores": [{"period": 1, "value": games}]}
                                      for player, games in [("A Player", 6), ("B Player", 3)]]}
        self.board = {"events": [{"id": "123", "groupings": [{"competitions": [self.match]}]}]}
        self.spec = {"players": ["B Player", "A Player"], "espn_code": "345",
                     "set_available_seconds": [30.0]}

    def test_boundaries_and_real_prompt_path(self):
        timeline = prepare(self.spec, self.board)
        self.assertEqual(timeline["event_id"], "123")
        self.assertEqual(timeline["espn_code"], "345")
        self.assertNotIn("6", context_at(timeline, 29.999))
        self.assertIn("6–3", context_at(timeline, 30))
        row = {"center_seconds": 29.99, "players": [], "frames": [
            {"source_frame": i, "timestamp": t, "path": str(i)}
            for i, t in enumerate([29.8, 30., 30.2])]}
        row["espn_summary"] = context_at(timeline, row["center_seconds"])
        parts = input_parts(row, "local:")
        self.assertIn("A Player faces B Player.", parts[1]["text"])
        self.assertNotIn("6–3", str(parts))
        self.assertEqual(sum("fileData" in part for part in parts), 3)

    def test_partial_snapshot_and_mismatched_code(self):
        self.match["status"]["type"]["completed"] = False
        self.assertNotIn("6", context_at(prepare(self.spec, self.board), 35))
        self.spec["espn_code"] = "123"
        with self.assertRaises(ValueError):
            prepare(self.spec, self.board)

    def test_aligned_play_inclusion(self):
        self.spec["play_available_seconds"] = {"23": 10}
        plays = [{"id": "23", "text": "A. Player serves an ace. More detail."},
                 {"id": "24", "text": "Another ace."}]
        timeline = prepare(self.spec, self.board, plays)
        self.assertNotIn("serves an ace", context_at(timeline, 9))
        self.assertEqual(context_at(timeline, 10), "A Player faces B Player. A Player serves an ace.")
        with self.assertRaises(ValueError):
            prepare(self.spec, self.board, [])
