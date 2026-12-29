"""Small CPU-only negative controls for the joint evidence."""
import unittest
from verify_joint import DIMS, unique, weighted


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.row = {"q3o": 3.75}
        for name in DIMS:
            self.row[name] = ""
            self.row[name + "_weight"] = 0
        self.row.update(key=2.5, key_weight=5, genre=5, genre_weight=5)

    def test_fractional_key_and_not_applicable(self):
        self.assertEqual(weighted(self.row), 3.75)

    def test_invalid_key_weight(self):
        self.row["key_weight"] = 0
        self.assertRaises(ValueError, weighted, self.row)

    def test_fractional_ordinary_dimension(self):
        self.row.update(genre=2.5, q3o=2.5)
        self.assertRaises(ValueError, weighted, self.row)

    def test_corrupt_total(self):
        self.row["q3o"] = 0
        self.assertRaises(ValueError, weighted, self.row)

    def test_duplicate_slot(self):
        self.assertRaises(ValueError, unique, [{"slot_id": "x"}]*2, 2)

    def test_missing_slot(self):
        self.assertRaises(ValueError, unique, [{"slot_id": "x"}], 2)


if __name__ == "__main__":
    unittest.main()
