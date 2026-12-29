"""Audit two private annotation packs and link identical inputs to ViewProbe's first study."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from ingest import check, validate_archive, sha, read

ROOT = Path(__file__).resolve().parent
BENCHMARKS = ("CityCube", "UrBench", "SpatialUAV")


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def signature(row, digests):
    return (row["benchmark"], row["task"], row["question"], row["options"], row["answer"],
            row["answer_type"], row["view_ids"], digests)


def review_status(annotation):
    if "example" in annotation.get("annotator", "").casefold():
        return "example"
    if annotation["review_status"] != "completed":
        return "pending"
    return {"include": "included", "exclude": "excluded"}.get(
        annotation["selection_decision"], "review")


def pack(folder, topic):
    root = folder.resolve()
    manifest = read(root / "data/manifest.json")
    check(manifest["contains_model_outputs"] is False, "Expected annotation-only data")
    rows = [json.loads(line) for line in (root / "data/records.jsonl").read_text(
        encoding="utf8").splitlines() if line.strip()]
    check(rows == manifest["records"], "Manifest and records disagree")
    state = read(root / "annotations/state.json")["annotations"]
    keys = [r["sample_id"] for r in rows]
    check(len(set(keys)) == len(keys) and set(keys) == set(state), "Duplicate or stale IDs")
    check(Counter(r["benchmark"] for r in rows) == manifest["candidate_counts"], "Bad counts")
    # The state changes as annotations are saved. Cross-check its CSV mirror rather
    # than requiring the two mutable files to retain their distribution checksums.
    with (root / f"annotations/topic{topic}_annotations.csv").open(
            encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.DictReader(stream))
    mirror = {line["sample_id"]: line for line in saved}
    check(len(mirror) == len(saved) and set(mirror) == set(keys), "Stale annotation CSV")
    files = {}
    for r in rows:
        sid = r["sample_id"]
        line = mirror[sid]
        check(line["task"] == r["task"] and line["benchmark"] == r["benchmark"],
              "CSV references a different question")
        check(json.loads(line["view_roles_json"]) == state[sid]["view_roles"] and all(
            line.get(k) == v for k, v in state[sid].items() if k != "view_roles"),
            "State and CSV annotations differ. Finish saving the pack first.")
        views = r["view_ids"]
        check(views and len(views) == len(set(views)) == len(r["images"]) == len(r["image_metadata"]),
              "Misaligned views")
        check(set(state[sid]["view_roles"]) == set(views), "Stale role labels")
        check(r["benchmark"] in BENCHMARKS and r["split_clean"] in ("train", "val", "test"),
              "Unknown benchmark or split")
        check(r["physical_site_id"] and r[f"topic{topic}_bundle_id"], "Missing group")
        if r["answer_type"] == "multiple_choice":
            check(r["answer"] in r["options"], "Unknown answer label")
        check(r["answer"], "Missing reference")
        assets = []
        for label, name, meta in zip(views, r["images"], r["image_metadata"]):
            p = (root / name).resolve()
            check(p.is_relative_to(root / "assets") and p.is_file(), "Invalid asset path")
            if p not in files:
                files[p] = sha(p)
            check(label == meta["view_id"] and name == meta["path"] and
                  files[p] == meta["sha256"] and p.stat().st_size == meta["bytes"],
                  "Image checksum or slot mismatch")
            assets.append(files[p])
        yield sid, r, assets, review_status(state[sid])


def components(edges):
    """Transitive closure. A single shared image can join two otherwise distinct sites."""
    parent = {k: k for k in edges}

    def find(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    owner = {}
    for key, tokens in edges.items():
        for token in tokens:
            a, b = find(key), find(owner.setdefault(token, key))
            parent[max(a, b)] = min(a, b)
    return {k: find(k) for k in parent}


def collect(topic1, topic2, topic3):
    rows, edges, split = {}, defaultdict(set), defaultdict(set)
    for n, base in [(2, topic2), (3, topic3)]:
        for sid, r, assets, status in pack(base, n):
            first = rows.setdefault(sid, dict(record=r, hashes=assets, root=base.resolve(),
                                              status={}, historical=""))
            check(signature(r, assets) == signature(first["record"], first["hashes"]),
                  "Shared sample ID points to different inputs")
            first.setdefault("positions", {})[n] = r["record_index"] + 1
            first["status"][n] = status
            split[sid].add(r["split_clean"])
            for field in ("scene_group_id", "event_or_object_group_id", "physical_site_id",
                          f"topic{n}_bundle_id"):
                if r.get(field):
                    edges[sid].add(("bundle" if field.startswith("topic") else field, r[field]))
            edges[sid].update(("image", h) for h in assets)

    if topic1:
        root = topic1.resolve()
        _, clean, signatures, _, _ = validate_archive(root)
        for i, (sid, r) in enumerate(sorted(clean.items()), 1):
            if sid in rows:
                old = list(signatures[r["run_key"]][3])
                case = rows[sid]
                if signature(r, old) == signature(case["record"], case["hashes"]):
                    case["historical"] = f"Q{i:02d}"
                else:
                    raise ValueError("Historical ID has changed. Review before joining.")

    groups = components(edges)
    splits = defaultdict(set)
    for sid, group in groups.items():
        splits[group].update(split[sid])
    names = {x: f"G{i:03d}" for i, x in enumerate(sorted(splits), 1)}
    for i, (sid, case) in enumerate(sorted(rows.items()), 1):
        labels = splits[groups[sid]]
        partition = next(iter(labels)) if len(labels) == 1 else "quarantine"
        case.update(item=f"V{i:03d}", group=names[groups[sid]], partition=partition)
    return sorted(rows.values(), key=lambda c: c["item"])


def queue(cases, topic, targets):
    """First-pass work order only. No answer, model result or suitability label is used."""
    chosen, used = [], set()
    for benchmark in BENCHMARKS:
        counts, partitions = Counter(), Counter()
        pool = [c for c in cases if c["status"].get(topic) == "pending"
                and c["record"]["benchmark"] == benchmark and c["partition"] != "quarantine"]
        for _ in range(targets[benchmark]):
            available = [c for c in pool if c["group"] not in used]
            if not available:
                break
            selected = min(available, key=lambda c: (
                counts[c["record"]["task"]], partitions[c["partition"]], c["item"]))
            used.add(selected["group"])
            counts[selected["record"]["task"]] += 1
            partitions[selected["partition"]] += 1
            chosen.append(dict(topic=topic, priority=len(chosen)+1, item=selected["item"],
                               position=selected["positions"][topic], benchmark=benchmark,
                               group=selected["group"], partition=selected["partition"]))
    return chosen


def anonymous(cases):
    return [dict(item=c["item"], benchmark=c["record"]["benchmark"],
                 views=len(c["hashes"]), topic2=c["status"].get(2, ""),
                 topic3=c["status"].get(3, ""), group=c["group"],
                 partition=c["partition"], historical=c["historical"]) for c in cases]


def report(rows):
    lines = []
    for cohort, items in [("T2", [r for r in rows if r["topic2"]]),
                          ("T3", [r for r in rows if r["topic3"]]),
                          ("Both", [r for r in rows if r["topic2"] and r["topic3"]]),
                          ("Union", rows)]:
        for benchmark in (*BENCHMARKS, "All"):
            subset = [r for r in items if benchmark == "All" or r["benchmark"] == benchmark]
            lines.append(dict(cohort=cohort, benchmark=benchmark, questions=len(subset),
                              groups=len({r["group"] for r in subset}),
                              historical=sum(bool(r["historical"]) for r in subset),
                              quarantined=sum(r["partition"] == "quarantine" for r in subset)))
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic1", type=Path)
    parser.add_argument("--topic2", type=Path)
    parser.add_argument("--topic3", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    if args.topic2 and args.topic3:
        data = anonymous(collect(args.topic1, args.topic2, args.topic3))
        write_table(args.out / "cohort.csv", data)
    elif args.topic1 or args.topic2 or args.topic3:
        parser.error("Supply both candidate packs, or omit all three paths.")
    else:
        with (ROOT / "data/cohort.csv").open(encoding="utf8") as file:
            data = list(csv.DictReader(file))
    write_table(args.out / "coverage.csv", report(data))
    for line in report(data):
        if line["benchmark"] == "All":
            print(line)
