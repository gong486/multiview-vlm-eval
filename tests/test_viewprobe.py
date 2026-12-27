import json
import tempfile
import unittest
from pathlib import Path

import analyze
import explore
import ingest
import matched


class ArchiveTests(unittest.TestCase):
    def test_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cases.jsonl"
            p.write_text('{"run_key":"a"}\n' * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                ingest.index(p)

    def test_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            with self.assertRaises(ValueError):
                ingest.local_image(root, "/other/topic1/assets/../../private.jpg")

    def test_restrict_option_set(self):
        r = dict(option_labels=["A", "B"], expected_answer="A",
                 option_first_token=dict(first_token_logits={"A": 30, "B": 30, "E": 1000}))
        self.assertAlmostEqual(ingest.gold_prob(r), .5)
        self.assertIsNone(ingest.gold_prob(dict(option_labels=[])))

    def test_matched_arms(self):
        rows = [dict(item="one", role=role, slot=role, mode=mode, hit=hit, gold_p=hit)
                for role, mode, hit in [("required", "remove", 0), ("distractor", "remove", 1),
                                        ("required", "gray", 1), ("distractor", "gray", 1)]]
        self.assertEqual([r["estimate"] for r in matched.compare(rows)][:3], [1, 0, -1])
        with self.assertRaises(ValueError):
            matched.compare(rows[:-1])

    def test_prompt_blinding(self):
        row = dict(labels=["v1", "v2"], question="Which?", gold="secret", role="required")
        encoded = json.dumps(matched.prompt(row))
        self.assertNotIn("secret", encoded)
        self.assertNotIn("required", encoded)
        self.assertEqual(encoded.count('"image"'), 2)


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = analyze.read(Path("data/outcomes.csv"))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.items, summary = analyze.analysis(cls.rows, cls.out)
        cls.all = {(r["model"], r["contrast"]): r for r in summary if r["benchmark"] == "All"}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_frozen_outputs(self):
        for name in ["summary.csv", "model_gap.csv", "by_item.csv"]:
            self.assertEqual((self.out / name).read_text(), (Path("results") / name).read_text())

    def test_unpaired_runs_rejected(self):
        with self.assertRaises(ValueError):
            analyze.analysis(self.rows[:-1], self.out)

    def test_question_weight(self):
        r = self.all["2B", "leave_one_out"]
        self.assertEqual((r["n"], r["variants"]), (50, 162))
        self.assertAlmostEqual(r["drop"], .1113333333)
        self.assertNotAlmostEqual(r["drop"], 16/162)

    def test_masks(self):
        for m in ("2B", "8B"):
            self.assertEqual(self.all[m, "mask_all"]["n"], 38)
            self.assertEqual(self.all[m, "mask_partial"]["n"], 11)
            self.assertEqual(self.all[m, "remove_vs_gray"]["n"], 9)

    def test_paired_roles(self):
        for model, gap in [("2B", 3/11), ("8B", 1.5/11)]:
            r = self.all[model, "role_gap"]
            self.assertEqual(r["n"], 11)
            self.assertAlmostEqual(r["drop"], gap)
            self.assertTrue(r["low"] <= 0 <= r["high"])
        self.assertEqual({r["benchmark"] for r in self.items if r["contrast"] == "role_gap"}, {"CityCube"})

    def test_option_identity_and_invalid_outputs(self):
        self.assertEqual(self.all["8B", "option_shuffle"]["same_option"], 27/40)
        self.assertEqual(self.all["2B", "option_shuffle"]["same_option"], 31/40)
        self.assertEqual(self.all["8B", "blank_all"]["valid_n"], 45)
        self.assertEqual(sum(not r["valid"] for r in self.rows), 12)

    def test_portable_explorer(self):
        cases = explore.cases(self.rows, None, self.out / "view.html")
        self.assertEqual(len(cases), 50)
        self.assertEqual(sum(len(b["cases"]) for b in cases.values()), 632)
        self.assertEqual(sum(len({c["group"] for c in b["cases"]}) for b in cases.values()), 493)
        for block in cases.values():
            for row in block["cases"]:
                self.assertNotIn("answer", row["2B"])
                self.assertNotIn("q", row)
                self.assertNotIn("views", row)
