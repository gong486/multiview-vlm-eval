"""Rebuild the public follow-up report, or a local, image-backed review copy."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from cohorts import ROOT, anonymous, check, collect, queue, read, write_table


def load(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def history(cohort, archive):
    """Restrict comparisons to one row per historical question, model and condition."""
    ids = {r["historical"]: r["item"] for r in cohort if r["historical"]}
    check(len(ids) == sum(bool(r["historical"]) for r in cohort), "Duplicate historical link")
    joined = defaultdict(dict)
    families = ("clean", "order_sync", "option_shuffle", "question_only", "blank_all")
    for r in archive:
        if r["item"] not in ids or r["family"] not in families:
            continue
        trial = joined[ids[r["item"]], r["model"]]
        check(r["family"] not in trial, "Duplicate condition")
        check(r["correct"] in ("0", "1") and r["same_option"] in ("", "0", "1"),
              "Invalid historical score")
        trial[r["family"]] = r
    totals, details = [], defaultdict(list)
    for model in ("2B", "8B"):
        for family in families[1:]:
            trials = []
            for item in sorted(ids.values()):
                record = joined[item, model]
                check("clean" in record, "No baseline")
                if family not in record:
                    check(family == "option_shuffle" and all(
                        r["benchmark"] == "SpatialUAV" for r in record.values()), "Missing condition")
                    continue
                base, alt = record["clean"], record[family]
                check(base["group"] != alt["group"], "Unchanged model input")
                trials.append((base, alt))
                details[item].append([model, family, base["correct"], alt["correct"],
                                      alt["same_option"]])
            if not trials:
                continue
            totals.append(dict(model=model, condition=family, questions=len(trials),
                               invalid_before=sum(b["valid"] == "0" for b, _ in trials),
                               invalid_after=sum(r["valid"] == "0" for _, r in trials),
                               before=sum(int(b["correct"]) for b, _ in trials),
                               after=sum(int(r["correct"]) for _, r in trials),
                               gained=sum(b["correct"] < r["correct"] for b, r in trials),
                               lost=sum(b["correct"] > r["correct"] for b, r in trials),
                               comparable=sum(r["same_option"] != "" for _, r in trials)
                               if family == "option_shuffle" else "",
                               changed=sum(r["same_option"] == "0" for _, r in trials)
                               if family == "option_shuffle" else ""))
    return totals, details


def summarize(rows):
    seen = set()
    methods = {}
    for r in rows:
        key = r["item"], r["method"], r["order"]
        check(key not in seen and key[2] in ("AB", "BA"), "Duplicate or invalid direction")
        seen.add(key)
        methods.setdefault(key[1], []).append(r)
    items = {r["item"] for r in rows}
    stats = []
    for method, part in methods.items():
        check(len(part) == 2 * len(items), "Incomplete direction grid")
        errors = [float(r["error_deg"]) for r in part if r["error_deg"]]
        check(all(0 <= e <= 180 for e in errors), "Invalid angle error")
        stats.append(dict(method=method, attempts=len(part), returned=len(errors),
                          abstained=len(part)-len(errors), within_5=sum(e <= 5 for e in errors),
                          median_deg=round(median(errors), 4) if errors else ""))
    return stats


def build(out, paths=None):
    rows = load(ROOT / "data/cohort.csv")
    rotation = load(ROOT / "results/rotation.csv")
    outcomes = load(ROOT / "data/outcomes.csv")
    totals, detail = history(rows, outcomes)
    stats = summarize(rotation)
    write_table(out / "historical.csv", totals)
    write_table(out / "estimators.csv", stats)
    context = dict(cohort=rows, rotation=rotation, stats=stats, history=detail, totals=totals)
    if paths:
        from rotation import pairs
        cases = collect(*paths)
        reference = anonymous(cases)
        for r, expected in zip(reference, rows):
            check(all(str(r[k]) == expected[k] for k in ("item", "historical", "group",
                  "benchmark", "views", "partition")), "Different snapshot. Rebuild before linking.")
        check(len(reference) == len(rows), "Wrong number of records")
        context["cohort"] = reference
        context["private"] = {}
        context["queues"] = {}
        for n, folder in enumerate(paths[1:], 2):
            targets = read(folder / "data/manifest.json")["selection_targets"]
            work = queue(cases, n, targets)
            context["queues"][n] = work
            if work:
                write_table(out / f"topic{n}_queue.csv", work)
        for c in cases:
            r = c["record"]
            context["private"][c["item"]] = dict(
                positions=c["positions"], task=r["task"], question=r["question"], options=r["options"], answer=r["answer"],
                views=[[name, (c["root"] / image).as_uri()] for name, image in
                       zip(r["view_ids"], r["images"])])
        for c, target in pairs(cases):
            context["private"][c["item"]]["angles"] = [target, round((-target) % 360, 1)]
    payload = json.dumps(context, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (ROOT / "study.html").read_text("utf8").replace("/*DATA*/null", payload)
    path = out / ("private-review.html" if paths else "study.html")
    path.write_text(html, "utf8")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", nargs=3, type=Path, metavar=("TOPIC1", "TOPIC2", "TOPIC3"))
    args = parser.parse_args()
    build(ROOT / "outputs", args.private)
