# Measure It

Photograph a matchbox next to a bank card and report the matchbox's width and height in millimetres.
Pipeline: calibrate the camera, undistort, segment object and card with Mask R-CNN, scale pixels to
millimetres from the card, refuse when the result cannot be trusted.

## Setup
```
python -m venv .venv && .venv\Scripts\activate      # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt
pip freeze > requirements.lock.txt                  # commit this: it is the pinned set of versions I ran
```
Seed 20261129 and all training settings are in `models/config.json`.

## Run each stage (from the repo root)
1. Measure a printed square with a calliper, then `python -m calibration.calibrate calibration/images --square-mm <measured>`
   writes `calibration/camera_params.json` and prints the reprojection error.
   Check it: `python -m calibration.undistort some_photo.jpg straight.jpg` and look at straight edges.
2. Put raw photos named `img_001.jpg` to `img_100.jpg` in `dataset/raw/`, then
   `python -m dataset.prepare dataset/raw dataset/images`. Names must match `dataset/splits/*.txt`.
3. Label `dataset/images` in CVAT or Label Studio with two classes created in this order: `object`, `reference`.
   Export COCO 1.0 polygons to `dataset/annotations.json`.
4. Measure the card with a calliper and put the sizes in `measurement/reference.json`.
5. `python -m models.train`, then `python -m models.evaluate --split val`.
   Once, at the end: `python -m models.evaluate --split test --final --out measurement/results/test_metrics.json`.
6. One image to millimetres: `python -m inference.measure photo.jpg --overlay overlay.jpg`.
   Exit code 0 measured, 2 object not found, 3 reference not found, 4 refused.
7. Accuracy: fill `measurement/ground_truth.csv` (`image,width_mm,height_mm[,group]`, width is the shorter side),
   then `python -m measurement.accuracy measurement/ground_truth.csv dataset/raw --group`.
8. Web page: double-click `run_gui.bat` (or `python -m inference.web`) to pick a photo in Chrome and see the overlay and size.
9. Speed: `python -m measurement.benchmark photo.jpg`.

## Where things are
| What | File |
|---|---|
| Pixels to millimetres | `inference/geometry.py`, `scale_mm_per_px` |
| Undistortion applied | `calibration/undistort.py`, called from `inference/measure.py` |
| Refusal rules | `inference/pipeline.py`, `decide` |

## Hardware and capture
CPU: ___  RAM: ___  GPU: none  OS: ___
Camera: ___  Resolution: ___ (locked)

## Dataset
Object: matchbox. Images: ___ (train 70, val 20, test 10). Labelling tool: ___. All photos taken by me.

## Weights
File: `models/weights/best.pt`  Link: ___  SHA-256: ___ (`certutil -hashfile models\weights\best.pt SHA256`)
