"""Check a frozen experiment archive and export only numeric outcomes and design labels."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from PIL import Image


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def index(path):
    rows = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["run_key"]
        check(key not in rows, f"Duplicate run key in {path.name}: {key}")
        rows[key] = row
    return rows


def local_image(root, remote):
    # The frozen manifest was recorded on Linux. Use only paths inside the two asset trees.
    relative = remote.replace("\\", "/").split("/topic1/")[-1]
    path = (root / relative).resolve()
    check(any(path.is_relative_to(root / d) for d in ["assets", "behavior_interventions/assets"]),
          "Image outside the archive")
    check(path.is_file(), f"Missing image: {path.name}")
    return path


def gold_prob(row):
    labels = row["option_labels"]
    if not labels:
        return None
    logits = row["option_first_token"]["first_token_logits"]
    gold = row["expected_answer"]
    check(gold in labels and all(math.isfinite(logits[k]) for k in labels), "Invalid options")
    peak = max(logits[k] for k in labels)
    return math.exp(logits[gold] - peak) / sum(math.exp(logits[k] - peak) for k in labels)


def validate_archive(root):
    exp = root / "behavior_experiments"
    path = exp / "manifests/all_conditions.jsonl"
    audit = read(path.with_name("audit.json"))
    manifest = index(path)
    digest = sha(path)
    check(audit["manifest_sha256"] == digest, "Manifest checksum mismatch")
    check(Counter(x["condition_family"] for x in manifest.values()) == audit["by_condition_family"],
          "Manifest family counts differ from the audit")
    clean = {r["sample_id"]: r for r in manifest.values() if r["condition"] == "clean"}
    annotations = read(root / "annotations/state.json")["annotations"]
    selected = {s for s, a in annotations.items() if a["selection_decision"] == "include"}
    check(selected == set(clean) and len(selected) == audit["included_samples"], "Selection mismatch")
    files = {}
    signatures = {}
    for key, row in manifest.items():
        sid = row["sample_id"]
        check(key == sid + "::" + row["condition"] and sid in clean, "Invalid condition key")
        check(len(row["view_ids"]) == len(row["images"]), "Mismatched slots")
        paths = [local_image(root, name) for name in row["images"]]
        for p in paths:
            if p not in files:
                files[p] = sha(p)
        signatures[key] = (sid, row["question"], tuple(row["view_ids"]), tuple(files[p] for p in paths))

    for sid, base in clean.items():
        views = base["view_ids"]
        roles = annotations[sid]["view_roles"]
        check(roles == base["topic1_annotation"]["view_roles"], "Stale roles in manifest")
        check(set(views) == set(roles) and len(set(views)) == len(views), "Invalid view labels")
        blank = manifest[sid + "::blank_all"]
        check(blank["view_ids"] == views, "Blank order mismatch")
        meta = {x["view_id"]: x for x in base["image_metadata"]}
        required = [v for v in views if roles[v] == "required"]
        masked = manifest.get(sid + "::required_view_deletion")
        check(bool(required) == bool(masked), "Required-mask applicability mismatch")
        if masked:
            check(masked["view_ids"] == views and masked["question"] == base["question"],
                  "Mask changed question or slot order")
        for i, v in enumerate(views):
            original = local_image(root, base["images"][i])
            gray = local_image(root, blank["images"][i])
            check(files[original] == meta[v]["sha256"], "Source image checksum mismatch")
            with Image.open(original) as im, Image.open(gray) as pad:
                check(im.size == pad.size and pad.convert("RGB").getextrema() == ((127, 127),) * 3,
                      "Incorrect gray placeholder")
            if masked:
                expected = gray if v in required else original
                check(files[local_image(root, masked["images"][i])] == files[expected],
                      "Unexpected mask location")
            loo = manifest[sid + "::leave_one_out:" + v]
            check(loo["intervention"]["removed_role"] == roles[v]
                  and loo["view_ids"] == views[:i] + views[i+1:]
                  and loo["images"] == base["images"][:i] + base["images"][i+1:]
                  and loo["question"] == base["question"], "Invalid leave-one-out case")
    for row in manifest.values():
        base = clean[row["sample_id"]]
        if row["condition_family"] != "option_shuffle":
            # The SpatialUAV reorder script sometimes stripped the terminal full stop.
            expected = base["answer"]
            if row["benchmark"] == "SpatialUAV" and row["condition_family"] == "order_sync":
                check(row["answer"] in (expected, expected.removesuffix(".")), "Reference changed")
            else:
                check(row["answer"] == expected, "Unexpected reference change")
        if row["condition_family"] == "order_sync":
            perm = row["intervention"]["permutation"]
            check(sorted(perm) == list(range(len(base["view_ids"])))
                  and all(row[k] == [base[k][j] for j in perm] for k in ("view_ids", "images")),
                  "Invalid synchronized order")
    return manifest, clean, signatures, digest, len(files)


def validate_run(exp, name, manifest, signatures, digest):
    output = exp / "outputs" / name
    check(read(output / "run_config.json")["input_sha256"] == digest, "Run used another manifest")
    rows = index(output / "predictions.jsonl")
    check(rows.keys() == manifest.keys(), "Missing or unexpected predictions")
    seen = {}
    for key, row in rows.items():
        case = manifest[key]
        check(row["status"] == "completed", f"Incomplete prediction: {key}")
        for k in ("sample_id", "benchmark", "condition", "condition_family", "question",
                  "option_labels", "topic1_annotation"):
            check(row[k] == case[k], f"{key}: mismatched {k}")
        for pred, source in [("input_images", "images"), ("expected_answer", "answer"),
                             ("input_view_labels", "view_ids"), ("condition_metadata", "intervention")]:
            check(row[pred] == case[source], f"{key}: mismatched {pred}")
        check(type(row["correct"]) is bool and type(row["parse_valid"]) is bool, "Bad flags")
        if row["option_labels"]:
            check(row["correct"] == (row["parsed_answer"] == row["expected_answer"]), "MC score mismatch")
        result = (row["raw_prediction"], row["correct"], row["score"])
        check(seen.setdefault(signatures[key], result) == result, "Identical inputs disagree")
    report = read(exp / "reports" / name / "summary.json")["by_condition_family"]
    for family in {r["condition_family"] for r in rows.values()}:
        group = [r for r in rows.values() if r["condition_family"] == family]
        metric = report[family]
        for field, value in [("accuracy", mean(r["correct"] for r in group)),
                             ("mean_score", mean(r["score"] for r in group)),
                             ("parse_rate", mean(r["parse_valid"] for r in group))]:
            check(math.isclose(metric[field], value, abs_tol=1e-10), f"{family}: {field} mismatch")
    return rows


def export(root, out):
    root = root.resolve()
    manifest, clean, signatures, digest, files = validate_archive(root)
    exp = root / "behavior_experiments"
    # IDs are local to the analysis. No image, prompt, answer text, or source ID leaves the archive.
    ids = {s: f"Q{i:02d}" for i, s in enumerate(sorted(clean), 1)}
    groups = defaultdict(dict)
    results = []
    for size in ["2B", "8B"]:
        rows = validate_run(exp, "qwen3vl_" + size.lower(), manifest, signatures, digest)
        for key in sorted(rows):
            row = rows[key]
            sid = row["sample_id"]
            base = rows[sid + "::clean"]
            family = row["condition_family"]
            meta = row["condition_metadata"]
            info = groups[sid]
            group = info.setdefault(signatures[key], len(info) + 1)
            same = ""
            if family == "option_shuffle":
                mapping = meta["old_to_new_answer_labels"]
                labels = set(row["option_labels"])
                check(set(mapping) == set(mapping.values()) == labels and
                      mapping[base["expected_answer"]] == row["expected_answer"], "Bad option map")
                if base["parse_valid"] and row["parse_valid"]:
                    same = int(mapping[base["parsed_answer"]] == row["parsed_answer"])
            prob = gold_prob(row)
            results.append(dict(model=size, item=ids[sid], benchmark=row["benchmark"],
                                family=family, group=group, role=meta.get("removed_role", ""),
                                valid=int(row["parse_valid"]), correct=int(row["correct"]),
                                score=round(row["score"], 10), gold_p="" if prob is None else round(prob, 10),
                                same_option=same))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"Verified {files} image files, {len(manifest)} cases, {sum(map(len, groups.values()))} "
          f"distinct inputs per model. Exported {len(results)} outcomes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/outcomes.csv"))
    args = parser.parse_args()
    export(args.root, args.out)
