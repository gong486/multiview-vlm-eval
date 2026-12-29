"""Estimate clockwise image rotation from pixel correspondences, without reading a cue."""
import argparse
import math
import re
from pathlib import Path

import numpy as np

from cohorts import collect, write_table

ANGLE = re.compile(r"(\d+(?:\.\d+)?) degrees\.?", re.I)


def distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def pairs(cases):
    for c in cases:
        r = c["record"]
        if set(c["status"]) != {2, 3} or r["task"] != "A2A_Camera_Transformation":
            continue
        m = ANGLE.fullmatch(r["answer"].strip())
        if m and len(r["images"]) == 2 and "clockwise rotation angle" in r["question"]:
            angle = float(m[1]) % 360
            if distance(angle, -angle) > 0:
                yield c, angle


def estimate(a, b, norm, variant="SIFT"):
    import cv2
    left, desc = a
    right, other = b
    if desc is None or other is None or min(len(desc), len(other)) < 2:
        return None, 0, 0, []
    matches = cv2.BFMatcher(norm).knnMatch(desc, other, k=2)
    keep = [x for x, y in matches if x.distance < 0.75 * y.distance]
    if variant == "SIFT-mutual":
        reverse = cv2.BFMatcher(norm).knnMatch(other, desc, k=2)
        back = {(x.trainIdx, x.queryIdx) for x, y in reverse if x.distance < 0.75 * y.distance}
        keep = [m for m in keep if (m.queryIdx, m.trainIdx) in back]
    if variant == "SIFT-unique":
        # Multiple SIFT orientations may share the same pixel. Deduplicate coordinates.
        sources, targets, selected = set(), set(), []
        for m in sorted(keep, key=lambda match: match.distance):
            x, y = left[m.queryIdx].pt, right[m.trainIdx].pt
            if x not in sources and y not in targets:
                selected.append(m)
                sources.add(x)
                targets.add(y)
        keep = selected
    if len(keep) < 6:
        return None, len(keep), 0, []
    p = np.float32([left[m.queryIdx].pt for m in keep])
    q = np.float32([right[m.trainIdx].pt for m in keep])
    transform, mask = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC,
                                                  ransacReprojThreshold=3.0)
    if transform is None or mask.sum() < 6:
        return None, len(keep), int(mask.sum()) if mask is not None else 0, []
    if variant in ("SIFT-mutual", "SIFT-unique"):
        # A collapsed fit can map many points to one patch and report zero rotation.
        scale = math.hypot(*transform[:, 0])
        if not 0.5 <= scale <= 2:
            return None, len(keep), int(mask.sum()), []
    # Image coordinates have positive y downwards, so positive angles are clockwise.
    angle = math.degrees(math.atan2(transform[1, 0], transform[0, 0])) % 360
    links = np.column_stack([p, q])[mask.ravel().astype(bool)].tolist()
    return angle, len(keep), int(mask.sum()), links


def features(path, method):
    import cv2
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Unreadable image")
    return method.detectAndCompute(img, None)


def evaluate(cases):
    import cv2
    cv2.setNumThreads(1)
    cv2.setRNGSeed(3407)
    rows = []
    for case, gold in pairs(cases):
        for name, detector, norm in [
            ("ORB", cv2.ORB_create(nfeatures=3000), cv2.NORM_HAMMING),
            ("SIFT", cv2.SIFT_create(nfeatures=3000), cv2.NORM_L2),
        ]:
            a, b = [features(case["root"] / f, detector) for f in case["record"]["images"]]
            for method in ([name, "SIFT-mutual", "SIFT-unique"] if name == "SIFT" else [name]):
                predictions = []
                for rev, (u, v) in enumerate(((a, b), (b, a))):
                    value, n, inliers, links = estimate(u, v, norm, method)
                    # A large consensus can be explained by a single target coordinate.
                    unique = len({tuple(pt[2:]) for pt in links}) if links else ""
                    predictions.append(value)
                    ref = (-gold if rev else gold) % 360
                    rows.append(dict(item=case["item"], method=method, order="BA" if rev else "AB",
                                     matches=n, inliers=inliers, unique_targets=unique,
                                     error_deg="" if value is None else round(distance(value, ref), 4),
                                     cycle_deg=""))
                if None not in predictions:
                    rows[-1]["cycle_deg"] = round(distance(sum(predictions), 0), 4)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic2", type=Path)
    parser.add_argument("topic3", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    results = evaluate(collect(None, args.topic2, args.topic3))
    if not results:
        parser.error("No eligible pairs")
    write_table(args.out / "rotation.csv", results)
