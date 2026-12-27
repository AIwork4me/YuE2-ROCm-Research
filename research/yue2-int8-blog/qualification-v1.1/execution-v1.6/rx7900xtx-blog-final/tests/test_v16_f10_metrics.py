#!/usr/bin/env python3
"""v1.6 F10 regression tests (CPU only, no GPU, no numpy).

Covers the frozen selection rule:
  c0 win, c1 win, PER tie, PER+edits tie -> |hyp-ref|, full tuple tie -> candidate_index.
Covers the recompute fixtures (mini 5-prompt candidate tables + mini RTF vectors).
Covers repaired winner_changes.csv and RTF_FULL_384.csv invariants on the real
384-candidate data, plus the second independent validator result.

Run:  python3 F/tests/test_v16_f10_metrics.py -v
"""
from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

F = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(F / "scripts"))

import v16_f10_metrics_lib as lib  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "f10_v16"


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def crow(pi, ci, per, edits, ref, hyp):
    return {
        "prompt_index": str(pi), "candidate_index": str(ci),
        "slot_id": "B_p%03d_c%d" % (pi, ci),
        "per": str(per), "asr_edits": str(edits),
        "asr_ref_phonemes": str(ref), "asr_hyp_phonemes": str(hyp),
    }


def pick(c0, c1):
    return lib.pick_winner(lib.candidate_selection_key(c0), lib.candidate_selection_key(c1))


class TestSelectionRule(unittest.TestCase):
    """c0 win, c1 win, PER tie, tie-break."""

    def test_c0_win_lower_per(self):
        self.assertEqual(pick(crow(0, 0, 0.10, 10, 100, 90), crow(0, 1, 0.20, 20, 100, 80)), "c0")

    def test_c1_win_lower_per(self):
        self.assertEqual(pick(crow(1, 0, 0.30, 30, 100, 70), crow(1, 1, 0.05, 5, 100, 95)), "c1")

    def test_per_tie_broken_by_edits(self):
        # same PER 0.10; c1 has fewer edits (9 < 10) and fewer reference phonemes (90).
        c0 = crow(2, 0, 0.10, 10, 100, 90)
        c1 = crow(2, 1, 0.10, 9, 90, 81)
        self.assertEqual(float(c0["per"]), float(c1["per"]))
        self.assertEqual(pick(c0, c1), "c1")

    def test_per_edits_tie_broken_by_abs_diff(self):
        c0 = crow(3, 0, 0.10, 10, 100, 90)  # |90-100| = 10
        c1 = crow(3, 1, 0.10, 10, 100, 95)  # |95-100| = 5
        self.assertEqual(pick(c0, c1), "c1")

    def test_full_tuple_tie_broken_by_candidate_index(self):
        c0 = crow(4, 0, 0.10, 10, 100, 90)
        c1 = crow(4, 1, 0.10, 10, 100, 90)
        self.assertEqual(lib.candidate_selection_key(c0)[:3], lib.candidate_selection_key(c1)[:3])
        self.assertEqual(pick(c0, c1), "c0")

    def test_selection_key_has_candidate_index_last(self):
        c0 = crow(0, 0, 0.10, 10, 100, 90)
        c1 = crow(0, 1, 0.10, 10, 100, 90)
        self.assertLess(lib.candidate_selection_key(c0), lib.candidate_selection_key(c1))


class TestFixtureRecompute(unittest.TestCase):
    """Recompute fixtures: 5-prompt mini tables covering all tie-break paths."""

    @classmethod
    def setUpClass(cls):
        cls.fb = read_csv(FIX / "mini_candidate_scores_fallback.csv")
        cls.nt = read_csv(FIX / "mini_candidate_scores_native.csv")
        cls.exp = read_csv(FIX / "mini_expected_winners.csv")

    def test_fixture_has_5_prompts_2_candidates(self):
        self.assertEqual(len(self.fb), 10)
        self.assertEqual(len(self.nt), 10)

    def test_fixture_winners_flips_match_expected(self):
        v13 = {int(r["prompt_index"]): r["winner_v13_w7900d"] for r in self.exp}
        recs = lib.build_winner_change_records(self.fb, self.nt, v13)
        self.assertEqual(len(recs), 5)
        for got, exp in zip(recs, self.exp):
            self.assertEqual(got["prompt_index"], exp["prompt_index"])
            self.assertEqual(got["winner_v14_fallback"], exp["winner_v14_fallback"], got["prompt_index"])
            self.assertEqual(got["winner_v15_native"], exp["winner_v15_native"], got["prompt_index"])
            self.assertEqual(bool(got["flip_fallback_to_native"]), exp["flip_fallback_to_native"] == "True")
            self.assertEqual(bool(got["flip_v13_to_native"]), exp["flip_v13_to_native"] == "True")
        self.assertEqual([bool(r["flip_fallback_to_native"]) for r in recs], [True, True, False, False, False])

    def test_fixture_ties_have_expected_winners(self):
        wn = lib.compute_prompt_winners(self.nt)
        wf = lib.compute_prompt_winners(self.fb)
        self.assertEqual(wf[2]["winner"], "c1")  # PER tie: edits 9<10
        self.assertEqual(wf[3]["winner"], "c1")  # PER+edits tie: abs diff 5<10
        self.assertEqual(wf[4]["winner"], "c0")  # full tuple tie: candidate_index
        self.assertEqual(wn[4]["winner"], "c0")

    def test_fixture_rtf_recompute(self):
        fx = json.loads((FIX / "mini_rtf_fixture.json").read_text())
        got = lib.cohort_stats(fx["rtf"], fx["client_wall_s"], fx["audio_seconds"])
        for k, v in fx["expected"].items():
            if isinstance(v, float):
                self.assertAlmostEqual(got[k], v, places=12, msg=k)
            else:
                self.assertEqual(got[k], v, msg=k)
        self.assertAlmostEqual(lib.percentile_linear(fx["rtf"], 50), 1.25, places=12)
        self.assertAlmostEqual(lib.percentile_linear(fx["rtf"], 95), 1.925, places=12)


class TestRepairedWinnerChanges(unittest.TestCase):
    """Invariants of the repaired F/winner_changes.csv on all 192 prompts."""

    @classmethod
    def setUpClass(cls):
        cls.wc = read_csv(F / "winner_changes.csv")
        cls.nat = read_csv(F / "candidate_scores_B.csv")
        cls.fb = read_csv(F / "v14_fallback_inherited" / "candidate_scores_B.csv")
        cls.nat_by = {(int(r["prompt_index"]), int(r["candidate_index"])): r for r in cls.nat}
        cls.fb_by = {(int(r["prompt_index"]), int(r["candidate_index"])): r for r in cls.fb}

    def test_192_rows_and_prompt_order(self):
        self.assertEqual(len(self.wc), 192)
        self.assertEqual([int(r["prompt_index"]) for r in self.wc], list(range(192)))

    def test_all_384_fallback_per_match_D_candidate_scores(self):
        for i in range(192):
            self.assertEqual(self.wc[i]["fallback_c0_per"], self.fb_by[(i, 0)]["per"], i)
            self.assertEqual(self.wc[i]["fallback_c1_per"], self.fb_by[(i, 1)]["per"], i)

    def test_all_384_native_per_match_F_candidate_scores(self):
        for i in range(192):
            self.assertEqual(self.wc[i]["native_c0_per"], self.nat_by[(i, 0)]["per"], i)
            self.assertEqual(self.wc[i]["native_c1_per"], self.nat_by[(i, 1)]["per"], i)

    def test_known_p105_values(self):
        self.assertEqual(float(self.wc[105]["fallback_c0_per"]), 6.354988399071925)
        self.assertEqual(float(self.wc[105]["fallback_c1_per"]), 0.9891724671307038)
        self.assertEqual(self.wc[105]["fallback_c0_per"], "6.354988399071925")
        self.assertEqual(self.wc[105]["fallback_c1_per"], "0.9891724671307038")

    def test_winners_match_tuple_rule(self):
        wn = lib.compute_prompt_winners(self.nat)
        wf = lib.compute_prompt_winners(self.fb)
        for i in range(192):
            self.assertEqual(self.wc[i]["winner_v15_native"], wn[i]["slot_id"], i)
            self.assertEqual(self.wc[i]["winner_v14_fallback"], wf[i]["slot_id"], i)

    def test_55_flips_verified_unchanged(self):
        flips = [i for i in range(192) if self.wc[i]["flip_fallback_to_native"] == "True"]
        self.assertEqual(len(flips), 55)
        for i in range(192):
            want = self.wc[i]["winner_v14_fallback"] != self.wc[i]["winner_v15_native"]
            self.assertEqual(self.wc[i]["flip_fallback_to_native"] == "True", want)
        self.assertEqual(sum(1 for i in range(192) if self.wc[i]["flip_v13_to_native"] == "True"), 79)

    def test_110_selected_slot_identifiers(self):
        s14 = {self.wc[i]["winner_v14_fallback"] for i in range(192)}
        s15 = {self.wc[i]["winner_v15_native"] for i in range(192)}
        self.assertEqual(len(s14), 192)
        self.assertEqual(len(s15), 192)
        self.assertEqual(len(s14 ^ s15), 110)
        self.assertEqual(len(s14 & s15), 137)
        self.assertEqual(len(s14 | s15), 247)

    def test_pre_repair_defect_was_189_rows(self):
        pre = read_csv(F / "analysis" / "f10_v16" / "winner_changes_pre_repair_v15.csv")
        bad_rows = sum(
            1 for i in range(192)
            if pre[i]["fallback_c0_per"] != self.fb_by[(i, 0)]["per"]
            or pre[i]["fallback_c1_per"] != self.fb_by[(i, 1)]["per"]
        )
        both_equal = sum(1 for r in pre if r["fallback_c0_per"] == r["fallback_c1_per"])
        self.assertEqual(bad_rows, 189)
        self.assertEqual(both_equal, 192)

    def test_real_tie_prompts(self):
        fb_ties = [i for i in range(192) if float(self.fb_by[(i, 0)]["per"]) == float(self.fb_by[(i, 1)]["per"])]
        nat_ties = [i for i in range(192) if float(self.nat_by[(i, 0)]["per"]) == float(self.nat_by[(i, 1)]["per"])]
        self.assertEqual(fb_ties, [15, 118, 120])
        self.assertEqual(nat_ties, [60, 74, 79, 86, 120])
        for i in nat_ties:  # full tuple tie -> candidate_index -> c0
            self.assertEqual(self.wc[i]["winner_v15_native"], "B_p%03d_c0" % i, i)


class TestRTFRepair(unittest.TestCase):
    """Invariants of the repaired RTF_FULL_384.csv and RTF_COHORTS.json."""

    @classmethod
    def setUpClass(cls):
        cls.rt = read_csv(F / "RTF_FULL_384.csv")
        cls.rt_by = {r["slot_id"]: r for r in cls.rt}
        cls.sel15 = {r["slot_id"] for r in read_csv(F / "selected_192_B.csv")}
        cls.sel14 = {r["slot_id"] for r in read_csv(F / "v14_fallback_inherited" / "selected_192_B.csv")}
        cls.co = json.loads((F / "analysis" / "f10_v16" / "RTF_COHORTS.json").read_text())

    def test_has_three_explicit_cohort_columns(self):
        for c in ("selected_v14_fallback", "selected_v15_native", "selected_v16_final"):
            self.assertIn(c, self.rt[0])
        self.assertNotIn("selected", self.rt[0])

    def test_flags_match_selection_sets(self):
        for c, s in (("selected_v14_fallback", self.sel14), ("selected_v15_native", self.sel15)):
            self.assertEqual({r["slot_id"] for r in self.rt if r[c] == "True"}, s)
            self.assertEqual(sum(1 for r in self.rt if r[c] == "True"), 192)
        self.assertEqual({r["slot_id"] for r in self.rt if r["selected_v16_final"] == "True"}, self.sel15)

    def test_v16_flag_equals_v15_flag_on_all_rows(self):
        for r in self.rt:
            self.assertEqual(r["selected_v16_final"], r["selected_v15_native"], r["slot_id"])

    def test_rtf_formula(self):
        for r in self.rt:
            audio = float(r["audio_seconds"])
            wall = float(r["client_wall_s"])
            self.assertAlmostEqual(float(r["rtf"]), wall / audio, places=6)
            self.assertLess(abs(float(r["rtf"]) - wall / audio), 1e-7, r["slot_id"])

    def test_weighted_and_percentile_targets(self):
        c = self.co["cohorts"]
        self.assertAlmostEqual(c["all_384"]["weighted_rtf"], 0.938151952953704, places=12)
        self.assertAlmostEqual(c["selected_v14_fallback"]["weighted_rtf"], 0.9312214195494926, places=12)
        self.assertAlmostEqual(c["selected_v15_native"]["weighted_rtf"], 0.9274021938873768, places=12)
        self.assertAlmostEqual(c["selected_v15_native"]["p50_rtf"], 0.9047564062563667, places=12)
        self.assertAlmostEqual(c["selected_v15_native"]["p95_rtf"], 1.0614467444776547, places=12)
        self.assertEqual(c["selected_v14_fallback"]["n_rtf_lt_1"], 160)
        self.assertEqual(c["selected_v15_native"]["n_rtf_lt_1"], 164)
        self.assertEqual(c["all_384"]["n_rtf_lt_1"], 308)
        self.assertEqual(c["selected_v16_final"], c["selected_v15_native"])

    def test_old_selected_was_v14_fallback_not_v15(self):
        pre = read_csv(F / "analysis" / "f10_v16" / "RTF_FULL_384_pre_repair_v15.csv")
        old_sel = {r["slot_id"] for r in pre if r["selected"] == "True"}
        self.assertEqual(old_sel, self.sel14)
        self.assertNotEqual(old_sel, self.sel15)
        self.assertEqual(len(old_sel ^ self.sel15), 110)


class TestValidatorAndAudit(unittest.TestCase):
    def test_independent_validator_verdict(self):
        v = json.loads((F / "analysis" / "f10_v16" / "INDEPENDENT_RECOMPUTE_V16.json").read_text())
        self.assertEqual(v["n_errors"], 0)
        self.assertEqual(v["verdict"], "PASS")
        self.assertEqual(v["counts"]["candidate_rows"], 384)
        self.assertEqual(v["counts"]["native_asr_repeats"], 1536)
        self.assertEqual(v["counts"]["metric_rows"], 1536)
        self.assertEqual(v["counts"]["selected_rows"], 192)

    def test_winner_repair_audit_records_189(self):
        a = json.loads((F / "analysis" / "f10_v16" / "winner_changes_repair_audit.json").read_text())
        self.assertEqual(a["defect"]["rows_changed"], 189)
        self.assertEqual(a["defect"]["cells_changed"], 189)
        self.assertEqual(a["winners"]["flip_fallback_to_native_count"], 55)
        self.assertTrue(a["winners"]["v1_5_flips_verified_unchanged"])
        self.assertTrue(a["p105_check"]["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
