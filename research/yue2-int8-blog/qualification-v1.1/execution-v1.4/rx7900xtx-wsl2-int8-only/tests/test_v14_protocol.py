#!/usr/bin/env python3
"""v1.4 fail-closed protocol regression tests (no GPU needed)."""
import csv, hashlib, json, pathlib, sys, unittest

D = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(D / "scripts"))
import b_only

class V14ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.mode = json.loads((D / "campaign_mode.json").read_text())

    def test_mode_validates(self):
        self.assertEqual(b_only.validate_mode(dict(self.mode))["allowed_arms"], ["B"])

    def test_mode_rejects_arm_expansion(self):
        m = dict(self.mode); m["allowed_arms"] = ["A", "B"]
        with self.assertRaises(ValueError): b_only.validate_mode(m)

    def test_mode_rejects_old_campaign(self):
        m = dict(self.mode); m["campaign"] = "execution-v1.3/rocm101-int8-only"
        with self.assertRaises(ValueError): b_only.validate_mode(m)

    def test_mode_rejects_missing_v14_gates(self):
        for key in ("require_hardware_identity", "require_24gb_receipts", "forbid_historical_scoring_merge"):
            m = dict(self.mode); m[key] = False
            with self.assertRaises(ValueError): b_only.validate_mode(m)

    def test_roster_384_seed_rule_and_B_only(self):
        path = D / "protocol/wsb_slots_B_384.csv"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), "aa3603050e596f64d2b64d7f7442da44386bee9cae2b814812689b7487567eda")
        rows = list(csv.DictReader(path.open()))
        self.assertEqual(len(rows), 384)
        ids = [r["slot_id"] for r in rows]
        self.assertEqual(len(set(ids)), 384)
        for r in rows:
            self.assertEqual(r["arm"], "B")
            i, j = int(r["prompt_index"]), int(r["candidate_index"])
            self.assertEqual(int(r["seed"]), (831001, 831019)[j] + i)
            self.assertEqual(r["slot_id"], f"B_p{i:03d}_c{j}")
        self.assertEqual({r["prompt_index"] for r in rows}.__len__(), 192)

    def test_source_protocol_byte_hashes(self):
        expect = {"protocol/PREREGISTRATION.json": "ec8c5902d7738d6f2bb1d7496815df1d8de4882a3423364d170e98685305cf39",
                  "protocol/wsb_slots.csv": "83c9fc709e5b4b45e7db51b0427efb94f9f0b15374b1e0ec18ce8fa8220d7c37"}
        for rel, want in expect.items():
            self.assertEqual(hashlib.sha256((D / rel).read_bytes()).hexdigest(), want, rel)

    def test_patch_hashes(self):
        expect = {"0001-sglang-gfx1100-compat-fused-int8-quant-server-identity.patch": "7c7de7906ca5588b9b63d66e6425666d37d6cdf9f303e4467b330c87a8f1bf2f",
                  "0002-flash-float-gfx1100.patch": "c22aa71173845b5b8231e28ef5c2397a23a6e682350b3993565d9b54b9fa49f2",
                  "0003-v14-24gb-memory-controls.patch": "479a184f76669023cd1a27b36ca96a73e9103cd74c4bc382c1f5fe3616e477f7"}
        for name, want in expect.items():
            self.assertEqual(hashlib.sha256((D / "patches" / name).read_bytes()).hexdigest(), want, name)

if __name__ == "__main__":
    unittest.main(verbosity=2)
