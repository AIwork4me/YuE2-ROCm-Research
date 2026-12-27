"""Small adversarial fixtures for public CPU checks."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v16_natural_rtf import RAW, compute, paired
from v16_public_projection import project


class PublicValidation(unittest.TestCase):
    def setUp(self):
        self.rows = [json.loads(line) for line in RAW.read_text().splitlines()]
        self.natural = [r for r in self.rows if r["group"] == "natural"]

    def test_primary_and_secondary(self):
        result = json.loads(compute()["NATURAL_RTF.json"])
        self.assertEqual(result["primary_verdict"], "INCONCLUSIVE")
        self.assertAlmostEqual(result["metrics"]["rtf_ratio"]["estimate"], 1.1092411571)

    def test_missing_arm(self):
        self.natural[0]["group"] = "fixed_4096"
        self.assertRaises(ValueError, paired, self.rows)

    def test_seed_mismatch(self):
        self.natural[0]["seed"] = -1
        self.assertRaises(ValueError, paired, self.rows)

    def test_zero_seconds(self):
        self.natural[0]["audio_seconds"] = 0
        self.assertRaises(ValueError, paired, self.rows)

    def test_unverified_dispatch(self):
        self.rows[0]["quant_dispatch_proof_ok"] = False
        self.assertRaises(ValueError, paired, self.rows)

    def test_hash_projection_and_collision(self):
        redacted = project({"nested": [{"text": "PRIVATE", "edits": 3}]}, "demo.json")
        self.assertNotIn("PRIVATE", json.dumps(redacted))
        self.assertEqual(redacted["nested"][0]["edits"], 3)
        self.assertRaises(ValueError, project, {"text": "PRIVATE", "text_private_sha256": 0}, "demo.json")


if __name__ == "__main__":
    unittest.main()
