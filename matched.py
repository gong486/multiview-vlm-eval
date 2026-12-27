"""Prepare matched remove/gray cases and optionally run a fresh, forced-choice Qwen3-VL probe."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from PIL import Image

from analyze import interval, write
from ingest import check, local_image, validate_archive


def design(root):
    manifest, clean, _, _, _ = validate_archive(root)
    for i, sid in enumerate(sorted(clean), 1):
        base = clean[sid]
        roles = base["topic1_annotation"]["view_roles"]
        if not {"distractor", "required"} <= set(roles.values()):
            continue
        check(bool(base["option_labels"]), "Forced choice requires multiple-choice items")
        views = base["view_ids"]
        original = base["images"]
        gray = manifest[sid + "::blank_all"]["images"]

        def case(mode, slot, labels, images):
            return dict(item=f"Q{i:02d}", mode=mode, slot=slot,
                        role=roles[slot] if slot else "", labels=labels,
                        images=[local_image(root, p).relative_to(root).as_posix() for p in images],
                        question=base["question"], options=base["option_labels"], gold=base["answer"])

        yield case("clean", "", views, original)
        for j, slot in enumerate(views):
            if roles[slot] not in {"required", "distractor"}:
                continue
            yield case("remove", slot, views[:j] + views[j+1:], original[:j] + original[j+1:])
            yield case("gray", slot, views, original[:j] + [gray[j]] + original[j+1:])


def prompt(row):
    parts = []
    for label in row["labels"]:
        parts.extend([{"type": "text", "text": f"{label}:\n"}, {"type": "image"}])
    parts.append({"type": "text", "text": row["question"] + "\nAnswer with one option letter only."})
    return [{"role": "user", "content": parts}]


def evaluate(root, cases, model_path, device):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True,
                                               min_pixels=50176, max_pixels=802816)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()
    for case in cases:
        images = []
        for path in case["images"]:
            with Image.open(root / path) as im:
                images.append(im.convert("RGB"))
        text = processor.apply_chat_template(prompt(case), tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images, return_tensors="pt").to(device)
        ids = [processor.tokenizer.encode(k, add_special_tokens=False) for k in case["options"]]
        check(all(len(token) == 1 for token in ids), "Option letter is not a single token")
        with torch.inference_mode():
            logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1].float()
            probs = torch.softmax(logits[[t[0] for t in ids]], dim=0).cpu().tolist()
        gold = case["options"].index(case["gold"])
        yield dict(item=case["item"], mode=case["mode"], slot=case["slot"], role=case["role"],
                   hit=int(probs.index(max(probs)) == gold), gold_p=probs[gold])


def compare(rows):
    pairs = defaultdict(dict)
    for row in rows:
        if row["mode"] == "clean":
            continue
        key = row["item"], row["role"], row["slot"]
        check(row["mode"] not in pairs[key], "Duplicate intervention")
        pairs[key][row["mode"]] = row
    check(pairs and all(set(x) == {"remove", "gray"} for x in pairs.values()), "Missing matched arm")
    estimates = []
    for metric in ["hit", "gold_p"]:
        gaps = defaultdict(dict)
        for mode in ["remove", "gray"]:
            blocks = defaultdict(lambda: defaultdict(list))
            for (item, role, _), pair in pairs.items():
                blocks[item][role].append(pair[mode][metric])
            for item, block in blocks.items():
                gaps[item][mode] = mean(block["distractor"]) - mean(block["required"])
        for name in ("remove", "gray", "gray_minus_remove"):
            values = [g["gray"] - g["remove"] if name == "gray_minus_remove" else g[name]
                      for _, g in sorted(gaps.items())]
            lo, hi = interval(values)
            estimates.append(dict(metric=metric, contrast=name, questions=len(values),
                                  estimate=mean(values), low=lo, high=hi))
    return estimates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/matched"))
    parser.add_argument("--model", type=Path, help="Local Qwen3-VL model directory")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = args.root.resolve()
    cases = list(design(root))
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "scores.csv"
    check(not output.exists(), "Choose a fresh --out directory for a new run")
    with (args.out / "cases.jsonl").open("w", encoding="utf8") as f:
        for row in cases:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Prepared {len(cases)} inputs. No inference unless --model is supplied.")
    if args.model:
        scores = list(evaluate(root, cases, args.model, args.device))
        write(output, scores)
        write(args.out / "contrasts.csv", compare(scores))
