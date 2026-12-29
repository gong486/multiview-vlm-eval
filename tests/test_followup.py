import tempfile
import unittest
from pathlib import Path

import arbitration
import cohorts
import rotation
import study


class LinkageTests(unittest.TestCase):
    def test_transitive_groups_and_namespaces(self):
        edges = {"a": [("image", 1)], "b": [("image", 1), ("site", 2)],
                 "c": [("site", 2)], "d": [("site", 1)]}
        self.assertEqual(cohorts.components(edges), dict(a="a", b="a", c="a", d="d"))
        self.assertEqual(cohorts.components(dict(reversed(list(edges.items())))),
                         cohorts.components(edges))

    def test_demo_is_excluded(self):
        self.assertEqual(cohorts.review_status(dict(annotator="codex_example",
                         selection_decision="include", review_status="completed")), "example")

    def test_queue_excludes_examples_and_shared_sites(self):
        cases = [dict(item=f"V{i}", positions={2: i}, status={2: state}, group=group,
                      record=dict(task="motion", benchmark="CityCube"), partition="train")
                 for i, (state, group) in enumerate([("example", "G1"), ("pending", "G2"),
                                                    ("pending", "G2"), ("pending", "G3")])]
        work = cohorts.queue(cases, 2, dict(CityCube=3, UrBench=0, SpatialUAV=0))
        self.assertEqual([r["group"] for r in work], ["G2", "G3"])

    def test_signature_includes_order_and_choices(self):
        r = dict(benchmark="X", task="task", question="?", options={"A": "a"},
                 answer="A", answer_type="multiple_choice", view_ids=["1", "2"])
        s = cohorts.signature(r, ["a", "b"])
        self.assertNotEqual(s, cohorts.signature(r, ["b", "a"]))
        self.assertNotEqual(s, cohorts.signature(dict(r, options={"A": "b"}), ["a", "b"]))

    def test_frozen_report(self):
        rows = study.load(cohorts.ROOT / "data/cohort.csv")
        totals = [x for x in cohorts.report(rows) if x["benchmark"] == "All"]
        self.assertEqual([(r["questions"], r["groups"], r["historical"]) for r in totals],
                         [(100, 81, 20), (100, 95, 21), (77, 75, 19), (123, 101, 22)])
        self.assertEqual(len(set(r["group"] for r in rows)),
                         len(set((r["group"], r["partition"]) for r in rows)))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            study.build(out)
            cohorts.write_table(out / "coverage.csv", cohorts.report(rows))
            for name in ("coverage", "estimators", "historical"):
                self.assertEqual(study.load(out / f"{name}.csv"),
                                 study.load(cohorts.ROOT / f"results/{name}.csv"))
            text = (out / "study.html").read_text("utf8")
            for token in ('"private":', "file://", "sample_id", "assets/", "codex_example"):
                self.assertNotIn(token, text)

    def test_estimate_failures_not_zero(self):
        rows = study.load(cohorts.ROOT / "results/rotation.csv")
        stats = {x["method"]: x for x in study.summarize(rows)}
        self.assertEqual(stats["SIFT-mutual"]["returned"], 4)
        self.assertEqual(stats["SIFT-mutual"]["abstained"], 16)
        bad = [x for x in rows if x["item"] == "V049" and x["method"] == "SIFT"]
        self.assertEqual([x["unique_targets"] for x in bad], ["1", "1"])
        self.assertEqual(float(bad[1]["cycle_deg"]), 0)
        with self.assertRaises(ValueError):
            study.summarize(rows[:-1])
        with self.assertRaises(ValueError):
            study.summarize(rows + rows[:1])


class CueTests(unittest.TestCase):
    def setUp(self):
        self.c = dict(item="V001", group="G001", status={2: "pending", 3: "pending"},
                      record=dict(task="A2A_Camera_Transformation", answer="80.0 degrees",
                                  images=["a", "b"], question="What clockwise rotation angle?"),
                      root=Path("."), hashes=["a", "b"])
        self.jobs, self.keys = arbitration.design([self.c])

    def run_policy(self, function):
        return arbitration.score(self.keys, [
            {"id": k, "response": function(row)} for k, row in self.keys.items()
        ])[0]

    def test_six_distinct_cells(self):
        self.assertEqual(len(self.jobs), 6)
        for job in self.jobs:
            self.assertEqual(set(job), {"id", "images", "prompt"})
            key = self.keys[job["id"]]
            if key["cue"] == "none":
                self.assertNotIn("degrees", job["prompt"])
            self.assertEqual(job["images"][0], key["order"].lower())
        self.c["record"]["answer"] = "80.0 degrees, 4.0 meters"
        self.assertFalse(list(rotation.pairs([self.c])))
        self.c["record"]["answer"] = "180.0 degrees"
        self.assertFalse(list(rotation.pairs([self.c])))

    def test_wrap_and_ties(self):
        self.assertEqual(rotation.distance(359, 1), 2)
        self.assertEqual(self.run_policy(lambda r: "0 degrees")["ties"], 2)
        self.assertIsNone(arbitration.parse("answer 110 degrees or 30 degrees"))
        self.assertIsNone(arbitration.parse("401 degrees"))

    def test_oracle_and_hint_copy(self):
        good = self.run_policy(lambda r: f"{r['gold']} degrees")
        self.assertEqual(good["image_nearer"], 2)
        self.assertEqual(good["conflict_minus_aligned"], 0)
        copied = self.run_policy(lambda r: {"A": "80 degrees", "B": "280 degrees",
                                            "none": "unknown"}[r["cue"]])
        self.assertEqual(copied["hint_nearer"], 2)
        self.assertEqual(copied["conflict_minus_aligned"], 160)
        self.assertEqual(copied["baseline_mae"], "")

    def test_incomplete_or_duplicate_run(self):
        responses = [dict(id=k, response="invalid") for k in self.keys]
        with self.assertRaises(ValueError):
            arbitration.score(self.keys, responses[:-1])
        with self.assertRaises(ValueError):
            arbitration.score(self.keys, responses + responses[:1])
        self.assertEqual(arbitration.score(self.keys, responses)[0]["conflict_valid"], 0)


if __name__ == "__main__":
    unittest.main()
