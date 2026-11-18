import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mcps"))
from server import find_fitness_alternatives


class AlternativeTests(unittest.TestCase):
    def test_match_preserves_pattern_and_constraints(self):
        result = find_fitness_alternatives("pull", "dumbbell", "no_floor,no_overhead")
        self.assertEqual([row["id"] for row in result["alternatives"]], ["db_row"])
        self.assertEqual(result["alternatives"][0]["pattern"], "pull")

    def test_no_invented_equipment_free_pull(self):
        result = find_fitness_alternatives("pull")
        self.assertEqual(result["status"], "no_match")
        self.assertTrue(all(row["missing_equipment"] for row in result["rejected"]))

    def test_constraints_can_remove_every_candidate(self):
        result = find_fitness_alternatives("push", "wall,dumbbell", "no_floor,no_overhead,no_hand_support")
        self.assertEqual(result["alternatives"], [])
        self.assertEqual(len(result["rejected"]), 4)

    def test_unknown_labels_are_rejected(self):
        for equipment, constraints in (("machine", ""), ("", "no_pain")):
            with self.assertRaises(ValueError):
                find_fitness_alternatives("push", equipment, constraints)


if __name__ == "__main__":
    unittest.main()
