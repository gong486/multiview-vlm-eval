"""Question-level paired analysis. Positive drops mean lower performance after intervention."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("valid", "correct", "same_option"):
            row[key] = int(row[key]) if row[key] else None
            if row[key] not in (0, 1) and not (key == "same_option" and row[key] is None):
                raise ValueError(f"Invalid {key}")
        for key in ("score", "gold_p"):
            row[key] = float(row[key]) if row[key] else None
            if row[key] is None and key == "gold_p":
                continue
            if not 0 <= row[key] <= 1:
                raise ValueError(f"Invalid {key}")
    return rows


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def interval(values, seed=3407):
    """Percentile bootstrap over paired question effects, never over individual views."""
    if len(values) < 2:
        return None, None
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(10000, len(x))).mean(axis=1)
    return tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))


def groupby(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def single(groups, family):
    if len(groups.get(family, [])) != 1:
        raise ValueError(f"Expected one {family} record per question")
    return groups[family][0]


def avg(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return mean(values) if values else None


def item_effects(rows):
    """Compute one contrast per question. Only compare roles observed on that question."""
    for item, block in sorted(groupby(rows, "item").items()):
        families = groupby(block, "family")
        base = single(families, "clean")
        blank = single(families, "blank_all")
        contrasts = [(f, [base], group) for f, group in families.items()]
        if "required_view_deletion" in families:
            mask = single(families, "required_view_deletion")
            if mask["group"] == blank["group"]:
                if mask["correct"] != blank["correct"]:
                    raise ValueError("Identical masks have different outcomes")
                contrasts.append(("mask_all", [base], [mask]))
            else:
                contrasts.append(("mask_partial", [base], [mask]))
        roles = groupby(families["leave_one_out"], "role")
        if "required" in roles and "distractor" in roles:
            req, dis = roles["required"], roles["distractor"]
            contrasts.extend([("loo_required", [base], req), ("loo_distractor", [base], dis),
                              ("role_gap", dis, req)])
            if len(req) == 1:
                # The full required mask and LOO target exactly the same single view here.
                contrasts.append(("remove_vs_gray", req, [single(families, "required_view_deletion")]))
        for name, before, after in contrasts:
            left, right = avg(before, "correct"), avg(after, "correct")
            a, b = avg(before, "gold_p"), avg(after, "gold_p")
            yield dict(model=base["model"], item=item, benchmark=base["benchmark"], contrast=name,
                       n_left=len(before), n_right=len(after), before=left, after=right,
                       drop=left-right, score_drop=avg(before, "score")-avg(after, "score"),
                       prob_drop=None if a is None or b is None else a-b,
                       valid=all(r["valid"] for r in before + after),
                       same_option=avg(after, "same_option"))


def summarize(rows):
    effects = [r["drop"] for r in rows]
    lo, hi = interval(effects)
    valid = [r for r in rows if r["valid"]]
    return dict(n=len(rows), variants=sum(r["n_right"] for r in rows),
                before=avg(rows, "before"), after=avg(rows, "after"), drop=mean(effects),
                low=lo, high=hi, worse=sum(x > 0 for x in effects), better=sum(x < 0 for x in effects),
                valid_n=len(valid), valid_drop=avg(valid, "drop"), score_drop=avg(rows, "score_drop"),
                mc_n=sum(r["prob_drop"] is not None for r in rows), prob_drop=avg(rows, "prob_drop"),
                same_option=avg(rows, "same_option"))


def analysis(rows, out):
    models = groupby(rows, "model")
    if set(models) != {"2B", "8B"}:
        raise ValueError("Expected both 2B and 8B runs")
    def design(block):
        return Counter((r["item"], r["benchmark"], r["family"], r["group"], r["role"]) for r in block)
    if design(models["2B"]) != design(models["8B"]):
        raise ValueError("Model runs cover different cases")
    items, summary, paired = [], [], []
    for model, block in sorted(models.items()):
        results = list(item_effects(block))
        items.extend(results)
        for bench, group in [("All", results), *sorted(groupby(results, "benchmark").items())]:
            for name, part in sorted(groupby(group, "contrast").items()):
                summary.append(dict(model=model, benchmark=bench, contrast=name, **summarize(part)))
    for name, group in sorted(groupby(items, "contrast").items()):
        differences = []
        for _, pair in sorted(groupby(group, "item").items()):
            by_model = groupby(pair, "model")
            differences.append(single(by_model, "8B")["drop"] - single(by_model, "2B")["drop"])
        low, high = interval(differences)
        paired.append(dict(contrast=name, n=len(differences), extra_drop_8b=mean(differences),
                           low=low, high=high))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "by_item.csv", items)
    write(out / "summary.csv", summary)
    write(out / "model_gap.csv", paired)
    return items, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/outcomes.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    _, summary = analysis(read(args.data), args.out)
    for row in summary:
        if row["benchmark"] == "All":
            print(f"{row['model']} {row['contrast']:25} n={row['n']:2}  "
                  f"{row['before']:6.1%} -> {row['after']:6.1%}  drop {100*row['drop']:+6.2f} pp")
