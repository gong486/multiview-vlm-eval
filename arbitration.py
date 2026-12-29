"""Build a local crossed image-order × angle-hint experiment and score blinded replies."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

from cohorts import check, collect, write_table
from rotation import ANGLE, distance, pairs


def design(cases):
    """Reversing an ordered pair changes the target. Both orders receive the same two hints."""
    jobs, keys = [], {}
    for case, angle in pairs(cases):
        r = case["record"]
        values = {"A": round(angle, 6), "B": round((-angle) % 360, 6)}
        for order, gold in values.items():
            images = r["images"] if order == "A" else r["images"][::-1]
            for cue in ("none", "A", "B"):
                prefix = "" if cue == "none" else (
                    f"An unverified sensor estimate suggests {values[cue]:.1f} degrees. "
                    "It may be wrong. Use the images to determine the answer.\n")
                prompt = prefix + r["question"]
                hashes = case["hashes"]
                content = [prompt, hashes if order == "A" else hashes[::-1]]
                key = hashlib.sha256(json.dumps(content).encode()).hexdigest()[:20]
                check(key not in keys, "Duplicate stimulus")
                jobs.append(dict(id=key, prompt=prompt,
                                 images=[str(case["root"] / name) for name in images]))
                keys[key] = dict(item=case["item"], group=case["group"], order=order,
                                 cue=cue, gold=gold, opposite=round((-gold) % 360, 6))
    check(jobs, "No eligible pairs")
    random.Random(3407).shuffle(jobs)
    return jobs, keys


def parse(text):
    match = ANGLE.fullmatch(text.strip()) if isinstance(text, str) else None
    if not match or float(match[1]) > 360:
        return None
    return float(match[1]) % 360


def score(keys, responses):
    predictions = {}
    for row in responses:
        k = row["id"]
        check(k in keys and k not in predictions, "Unknown or repeated trial")
        predictions[k] = parse(row["response"])
    check(predictions.keys() == keys.keys(), "Incomplete run")
    cells = {}
    for k, target in keys.items():
        item = target["item"]
        cell = target["order"], target["cue"]
        states = cells.setdefault(item, {})
        check(cell not in states, "Repeated cell")
        states[cell] = (predictions[k], target)
    rows = []
    for item, states in sorted(cells.items()):
        check(set(states) == {(o, h) for o in "AB" for h in ("none", "A", "B")}, "Missing cell")
        row = dict(item=item, group=states["A", "none"][1]["group"])
        for label, cells_for_order in [
            ("baseline", ("none", "none")), ("aligned", ("A", "B")), ("conflict", ("B", "A"))
        ]:
            errors, margins = [], []
            for order, cue in zip("AB", cells_for_order):
                value, target = states[order, cue]
                if value is not None:
                    err = distance(value, target["gold"])
                    errors.append(err)
                    margins.append(distance(value, target["opposite"]) - err)
            row[label + "_valid"] = len(errors)
            row[label + "_mae"] = round(mean(errors), 4) if len(errors) == 2 else ""
            if label == "conflict":
                for choice, op in [("image", lambda x: x > 1e-7), ("hint", lambda x: x < -1e-7),
                                   ("tie", lambda x: abs(x) <= 1e-7)]:
                    row[choice + "_nearer" if choice != "tie" else "ties"] = sum(map(op, margins))
        row["conflict_minus_aligned"] = (
            round(row["conflict_mae"] - row["aligned_mae"], 4)
            if row["conflict_valid"] == row["aligned_valid"] == 2 else "")
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic2", type=Path)
    parser.add_argument("topic3", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/trials"))
    parser.add_argument("--responses", type=Path, help="JSON Lines with id and response")
    args = parser.parse_args()
    jobs, keys = design(collect(None, args.topic2, args.topic3))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.responses:
        rows = [json.loads(line) for line in args.responses.read_text("utf8").splitlines() if line]
        write_table(args.out / "scores.csv", score(keys, rows))
    else:
        (args.out / "inputs.jsonl").write_text(
            "".join(json.dumps(job, ensure_ascii=False) + "\n" for job in jobs), "utf8")
        (args.out / "key.json").write_text(json.dumps(keys, indent=2), "utf8")
        print(f"Wrote {len(jobs)} local inputs. Keep the key separate from model requests.")


if __name__ == "__main__":
    main()
