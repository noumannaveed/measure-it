"""Accuracy against calliper readings, raw against undistorted, by condition, and by refusal threshold.

Usage: python -m measurement.accuracy measurement/calliper.csv dataset/raw --out measurement/results
calliper.csv columns: image, width_mm, height_mm [, group]. Width is the shorter side, height the longer.
Add a group column (for example tilt in degrees) and pass --group to see error per group.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2

from calibration.undistort import load_params, undistort
from inference.geometry import load_reference_mm
from inference.pipeline import Thresholds, decide, measure
from measurement.stats import row_errors, summarize
from models.build import load_config, load_trained


def to_row(name, truth, result):
    return {
        "image": name, "truth_width_mm": truth["width_mm"], "truth_height_mm": truth["height_mm"],
        "status": result.status, "reason": result.reason, "confidence": result.confidence,
        "width_mm": result.width_mm, "height_mm": result.height_mm,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calliper_csv", type=Path)
    parser.add_argument("images", type=Path, help="folder of raw (not undistorted) photos")
    parser.add_argument("--out", type=Path, default=Path("measurement/results"))
    parser.add_argument("--group", action="store_true", help="also summarise by the group column")
    parser.add_argument("--sweep", default="0.5,0.7,0.8,0.9,0.95", help="confidence thresholds to try")
    args = parser.parse_args()

    config = load_config()
    model, camera, reference = load_trained(config), load_params(), load_reference_mm()
    truths = list(csv.DictReader(args.calliper_csv.open()))
    for t in truths:
        t["width_mm"], t["height_mm"] = float(t["width_mm"]), float(t["height_mm"])

    undistorted, raw, groups = [], [], []
    limits = Thresholds()
    for truth in truths:
        image = cv2.imread(str(args.images / truth["image"]))
        undistorted.append(measure(model, undistort(image, camera), reference, config))
        raw.append(measure(model, image, reference, config))
        groups.append(truth.get("group", ""))

    args.out.mkdir(parents=True, exist_ok=True)
    table = []
    for truth, u, r in zip(truths, undistorted, raw):
        u, r = decide(u, limits), decide(r, limits)
        row_u, row_r = to_row(truth["image"], truth, u), to_row(truth["image"], truth, r)
        table.append((row_u, row_r))
    with (args.out / "accuracy_per_instance.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "truth_w", "truth_h", "undist_status", "undist_w", "undist_h", "undist_max_abs_err",
                         "raw_status", "raw_w", "raw_h", "raw_max_abs_err"])
        for u, r in table:
            row = [u["image"], u["truth_width_mm"], u["truth_height_mm"]]
            for x in (u, r):
                err = max(row_errors(x)[0]) if x["status"] == "ok" else ""
                row += [x["status"], round(x["width_mm"], 2), round(x["height_mm"], 2), err and round(err, 2)]
            writer.writerow(row)

    summary = {
        "undistorted": summarize([u for u, _ in table]),
        "raw": summarize([r for _, r in table]),
        "thresholds": limits.__dict__,
    }
    if args.group:
        by_group = defaultdict(list)
        for (u, _), g in zip(table, groups):
            by_group[g].append(u)
        summary["undistorted_by_group"] = {g: summarize(rows) for g, rows in sorted(by_group.items())}
    sweep = {}
    for value in (float(v) for v in args.sweep.split(",")):
        rows = [to_row(t["image"], t, decide(u, Thresholds(min_confidence=value))) for t, u in zip(truths, undistorted)]
        sweep[value] = summarize(rows)
    summary["confidence_sweep"] = sweep
    (args.out / "accuracy_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print((args.out / "accuracy_per_instance.csv").read_text())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
