"""Undistort raw photos and check them against the committed split lists.

Usage: python -m dataset.prepare dataset/raw dataset/images
Raw photos must be named img_001.jpg ... img_100.jpg to match dataset/splits/.
"""
import argparse
import sys
from pathlib import Path

import cv2

from calibration.undistort import load_params, undistort

SPLITS = Path(__file__).with_name("splits")


def split_names():
    return {name: (SPLITS / f"{name}.txt").read_text().split() for name in ("train", "val", "test")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    expected = {stem for stems in split_names().values() for stem in stems}
    raw = {p.stem: p for p in args.raw.glob("*.jpg")}
    unknown = sorted(set(raw) - expected)
    if unknown:
        sys.exit(f"not in any split list, rename or remove: {unknown}")
    params = load_params()
    args.out.mkdir(parents=True, exist_ok=True)
    for stem, path in sorted(raw.items()):
        cv2.imwrite(str(args.out / path.name), undistort(cv2.imread(str(path)), params))
    print(f"undistorted {len(raw)} of {len(expected)} planned images")


if __name__ == "__main__":
    main()
