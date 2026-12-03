"""Load saved camera parameters and remove lens distortion from images.

Usage: python -m calibration.undistort photo.jpg straightened.jpg
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

DEFAULT_PARAMS = Path(__file__).with_name("camera_params.json")


def load_params(path=DEFAULT_PARAMS):
    data = json.loads(Path(path).read_text())
    return {
        "image_size": tuple(data["image_size"]),
        "camera_matrix": np.array(data["camera_matrix"]),
        "dist_coeffs": np.array(data["dist_coeffs"]),
    }


def undistort(image, params):
    """Remove lens distortion. The image must have the resolution the camera was calibrated at."""
    size = image.shape[1], image.shape[0]
    if size != params["image_size"]:
        raise ValueError(f"image is {size}, camera was calibrated at {params['image_size']}")
    return cv2.undistort(image, params["camera_matrix"], params["dist_coeffs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS)
    args = parser.parse_args()
    image = cv2.imread(str(args.source))
    cv2.imwrite(str(args.target), undistort(image, load_params(args.params)))


if __name__ == "__main__":
    main()
