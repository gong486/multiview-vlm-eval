"""Build an offline explorer. Source text and image links require an explicit local archive."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

from analyze import read
from ingest import check, index, local_image


def cases(rows, root, output):
    data = {}
    sources = {}
    if root:
        exp = root.resolve() / "behavior_experiments"
        manifest = index(exp / "manifests/all_conditions.jsonl")
        sources = {m: index(exp / f"outputs/qwen3vl_{m.lower()}/predictions.jsonl")
                   for m in ("2B", "8B")}
        keys = sorted(manifest)
        check(len(keys) * 2 == len(rows), "Run ingest.py on this archive first")
        ids = {s: f"Q{i:02d}" for i, s in enumerate(sorted({x["sample_id"] for x in manifest.values()}), 1)}
    positions = {"2B": 0, "8B": 0}
    for r in rows:
        model = r["model"]
        block = data.setdefault(r["item"], {"bench": r["benchmark"], "cases": []})
        entry = dict(f=r["family"], role=r["role"], group=r["group"])
        score = dict(ok=r["correct"], valid=r["valid"], p=r["gold_p"], same=r["same_option"])
        if sources:
            k = keys[positions[model]]
            positions[model] += 1
            source = sources[model][k]
            check(ids[source["sample_id"]] == r["item"] and source["condition_family"] == r["family"]
                  and source["correct"] == r["correct"], "Mismatched or reordered source")
            score["answer"] = source["raw_prediction"]
            if model == "2B":
                entry.update(q=source["question"], gold=source["expected_answer"],
                             name=source["condition"], views=[])
                for label, path in zip(source["input_view_labels"], source["input_images"]):
                    image = local_image(root.resolve(), path)
                    rel = Path(os.path.relpath(image, output.parent)).as_posix()
                    entry["views"].append([label, quote(rel)])
        if model == "2B":
            block["cases"].append(entry)
        else:
            i = block.get("pos", 0)
            original = block["cases"][i]
            check(all(original[k] == v for k, v in entry.items()), "Unaligned model records")
            entry = original
            block["pos"] = i + 1
        entry[model] = score
    for block in data.values():
        check(block.pop("pos", 0) == len(block["cases"]), "Missing pairs")
    return data


def build(rows, root, out):
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    payload = json.dumps(cases(rows, root, out), ensure_ascii=False).replace("<", "\\u003c")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(template.replace("/*PAYLOAD*/", payload), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Include private text and links to local images")
    parser.add_argument("--data", type=Path, default=Path("data/outcomes.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/explorer.html"))
    args = parser.parse_args()
    build(read(args.data), args.archive, args.out)
