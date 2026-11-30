"""One command, image to millimetres.

Usage: python -m inference.measure photo.jpg --overlay overlay.jpg
Exit codes: 0 measured, 2 object not found, 3 reference not found, 4 refused as untrustworthy.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

from calibration.undistort import load_params, undistort
from inference.geometry import load_reference_mm
from inference.pipeline import Thresholds, decide, draw_overlay, measure
from models.build import load_config, load_trained

EXIT_CODES = {"ok": 0, "object_not_found": 2, "reference_not_found": 3, "untrusted": 4}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--overlay", type=Path, default=Path("overlay.jpg"))
    parser.add_argument("--min-confidence", type=float, default=Thresholds.min_confidence)
    args = parser.parse_args()

    config = load_config()
    image = cv2.imread(str(args.image))
    if image is None:
        sys.exit(f"cannot read {args.image}")
    image = undistort(image, load_params())
    result = decide(
        measure(load_trained(config), image, load_reference_mm(), config),
        Thresholds(min_confidence=args.min_confidence),
    )
    cv2.imwrite(str(args.overlay), draw_overlay(image, result))
    report = {"status": result.status}
    if result.status == "ok":
        report.update(width_mm=round(result.width_mm, 2), height_mm=round(result.height_mm, 2),
                      width_cm=round(result.width_mm / 10, 2), height_cm=round(result.height_mm / 10, 2),
                      confidence=round(result.confidence, 3))
    else:
        report["reason"] = result.reason
    print(json.dumps(report))
    sys.exit(EXIT_CODES[result.status])


if __name__ == "__main__":
    main()
