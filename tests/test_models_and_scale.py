"""Offline tests for ScoreScale and the data structures."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from anchor_rank.models import Anchor, AnchorPool, Sample
from anchor_rank.scale import ScoreScale


class ScaleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scale = ScoreScale(min_score=1.0, max_score=9.0, step=0.5, decimals=1, unit="point")

    def test_grid_has_17_levels(self) -> None:
        grid = self.scale.grid()
        self.assertEqual(len(grid), 17)
        self.assertEqual(grid[0], 1.0)
        self.assertEqual(grid[-1], 9.0)
        self.assertIn(6.5, grid)

    def test_snap_half_up_and_clip(self) -> None:
        self.assertEqual(self.scale.snap(6.25), 6.5)
        self.assertEqual(self.scale.snap(6.74), 6.5)  # 6.74 is nearer 6.5 than 7.0
        self.assertEqual(self.scale.snap(6.75), 7.0)
        self.assertEqual(self.scale.snap(12.0), 9.0)
        self.assertEqual(self.scale.snap(-3.0), 1.0)

    def test_format_and_label(self) -> None:
        self.assertEqual(self.scale.format(6.5), "6.5")
        self.assertEqual(self.scale.label_for(6.5), "6.5")
        labelled = ScoreScale(1, 9, 1, labels={9: "Excellent"})
        self.assertEqual(labelled.label_for(9), "Excellent")
        self.assertEqual(labelled.label_for(5), "5.0")

    def test_invalid_scale(self) -> None:
        with self.assertRaises(ValueError):
            ScoreScale(1, 9, 0)
        with self.assertRaises(ValueError):
            ScoreScale(9, 1, 1)


class ModelTests(unittest.TestCase):
    def test_sample_requires_text(self) -> None:
        with self.assertRaises(ValueError):
            Sample(id="x", text="   ")
        s = Sample.from_dict({"id": 3, "text": "hello", "label": "6.5"})
        self.assertEqual(s.label, 6.5)

    def test_anchor_pool_validation_and_distribution(self) -> None:
        pool = AnchorPool.from_list([
            {"id": "b", "text": "t1", "score": 6.0},
            {"id": "a", "text": "t2", "score": 6.0},
            {"id": "c", "text": "t3", "score": 7.0},
        ])
        self.assertEqual(pool.score_levels, [6.0, 7.0])
        self.assertEqual(pool.distribution(), {"6": 2, "7": 1})
        with self.assertRaises(ValueError):
            AnchorPool(name="dup", anchors=[Anchor("x", "a", 1.0), Anchor("x", "b", 2.0)])
        with self.assertRaises(ValueError):
            AnchorPool(name="empty", anchors=[])

    def test_pivot_strategies(self) -> None:
        pool = AnchorPool.from_list([
            {"id": "s1", "text": "short", "score": 6.0},
            {"id": "s2", "text": "a much longer anchor text", "score": 6.0},
        ])
        first = pool.pivot_anchors("sample-1", "first")
        self.assertEqual(first[0].id, "s1")
        hashed_a = pool.pivot_anchors("sample-1", "stable_hash")[0]
        hashed_b = pool.pivot_anchors("sample-1", "stable_hash")[0]
        self.assertEqual(hashed_a.id, hashed_b.id)  # deterministic per sample
        median = pool.pivot_anchors("sample-1", "median_length")[0]
        self.assertEqual(median.id, "s2")  # upper median of [5, 24] is 24
        with self.assertRaises(ValueError):
            pool.pivot_anchors("sample-1", "nope")

    def test_pool_file_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "anchors.json"
            p.write_text(json.dumps({
                "name": "demo",
                "anchors": [{"id": "a1", "text": "x", "score": 5.0, "label": "Low"}],
            }), encoding="utf-8")
            pool = AnchorPool.from_file(p)
            self.assertEqual(pool.name, "demo")
            self.assertEqual(pool.anchors[0].label, "Low")


if __name__ == "__main__":
    unittest.main()
