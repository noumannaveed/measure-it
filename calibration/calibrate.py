"""Calibrate a camera from checkerboard photos and save the parameters as JSON.

Usage: python -m calibration.calibrate calibration/images --square-mm 24.8
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CORNER_REFINE = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
MIN_IMAGES = 20
# Radial k1, k2 only: with k3 and tangential terms free the fit gave k3 around -21 for the same error.
MODEL_FLAGS = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST


def find_corners(paths, pattern):
    """Return (names, image_points, image_size) for photos where the full board is found."""
    names, image_points, size = [], [], None
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        this_size = gray.shape[::-1]
        if size is not None and this_size != size:
            sys.exit(f"{path.name} is {this_size}, expected {size}: every photo needs one resolution")
        size = this_size
        found, corners = cv2.findChessboardCorners(gray, pattern)
        if not found:
            print(f"board not found: {path.name}")
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CORNER_REFINE)
        names.append(path.name)
        image_points.append(corners)
    return names, image_points, size


def per_image_errors(object_points, image_points, rvecs, tvecs, matrix, dist):
    """RMS distance in pixels between detected corners and where the model projects them."""
    errors = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, matrix, dist)
        diff = img.reshape(-1, 2) - projected.reshape(-1, 2)
        errors.append(float(np.sqrt((diff ** 2).sum(axis=1).mean())))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="folder of checkerboard photos")
    parser.add_argument("--square-mm", type=float, required=True, help="square size measured with a calliper")
    parser.add_argument("--cols", type=int, default=9, help="inner corners along the long side")
    parser.add_argument("--rows", type=int, default=7, help="inner corners along the short side")
    parser.add_argument("--out", type=Path, default=Path("calibration/camera_params.json"))
    args = parser.parse_args()

    pattern = (args.cols, args.rows)
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    names, image_points, size = find_corners(paths, pattern)
    if len(names) < MIN_IMAGES:
        sys.exit(f"only {len(names)} usable photos out of {len(paths)}; the assessment needs {MIN_IMAGES}")

    board = np.zeros((args.cols * args.rows, 3), np.float32)
    board[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_mm
    object_points = [board] * len(names)

    rms, matrix, dist, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, size, None, None, flags=MODEL_FLAGS)
    errors = per_image_errors(object_points, image_points, rvecs, tvecs, matrix, dist)

    params = {
        "image_size": list(size),
        "camera_matrix": matrix.tolist(),
        "dist_coeffs": dist.ravel().tolist(),
        "reprojection_error_px": float(np.mean(errors)),
        "worst_image_error_px": max(errors),
        "opencv_rms_px": float(rms),
        "images_used": len(names),
        "images_total": len(paths),
        "square_mm": args.square_mm,
        "pattern_inner_corners": list(pattern),
    }
    args.out.write_text(json.dumps(params, indent=2) + "\n")
    print(json.dumps({k: v for k, v in params.items() if k not in {"camera_matrix", "dist_coeffs"}}, indent=2))


if __name__ == "__main__":
    main()
