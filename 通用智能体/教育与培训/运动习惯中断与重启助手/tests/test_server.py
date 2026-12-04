from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mcps"))
from server import review_fitness_habit


class HabitTests(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads((Path(__file__).resolve().parents[1] / "examples/checkins.json").read_text(encoding="utf-8"))

    def test_unknown_and_rest_are_outside_denominator(self):
        result = review_fitness_habit(json.dumps(self.rows), "2026-11-18")
        self.assertEqual(result["known_opportunities"], 2)
        self.assertEqual(result["observed_completion_percent"], 50)
        self.assertEqual(result["counts"]["unknown"], 1)
        self.assertEqual(result["counts"]["planned_rest"], 1)
        self.assertEqual(result["barriers"][0]["reason"], "time")

    def test_no_known_records_has_no_percentage(self):
        result = review_fitness_habit(json.dumps(self.rows[2:]), "2026-11-18")
        self.assertIsNone(result["observed_completion_percent"])
        self.assertEqual(result["barriers"], [])

    def test_duplicate_deduplicates_and_conflict_fails(self):
        rows = self.rows + [dict(self.rows[0])]
        result = review_fitness_habit(json.dumps(rows), "2026-11-18")
        self.assertEqual(result["duplicate_ids"], ["a"])
        rows[-1]["status"] = "missed"
        with self.assertRaises(ValueError):
            review_fitness_habit(json.dumps(rows), "2026-11-18")

    def test_inclusive_window_and_future_exclusion(self):
        rows = [dict(self.rows[0], id="first", date="2026-11-05"),
                dict(self.rows[0], id="old", date="2026-11-04"),
                dict(self.rows[0], id="future", date="2026-11-19")]
        result = review_fitness_habit(json.dumps(rows), "2026-11-18")
        self.assertEqual(result["included_ids"], ["first"])
        self.assertEqual(result["excluded_ids"], ["future", "old"])

    def test_discomfort_keeps_appropriate_fallback(self):
        rows = [dict(self.rows[1], reason="discomfort")]
        result = review_fitness_habit(json.dumps(rows), "2026-11-18")
        self.assertIn("暂停相关活动", result["barriers"][0]["fallback"])

    def test_invalid_status_and_reason(self):
        for field, value in (("status", "failed"), ("reason", "diagnosis")):
            rows = deepcopy(self.rows)
            rows[1][field] = value
            with self.assertRaises(ValueError):
                review_fitness_habit(json.dumps(rows), "2026-11-18")


if __name__ == "__main__":
    unittest.main()
