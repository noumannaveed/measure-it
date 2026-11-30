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
1. Measure a printed square with a ruler or calliper, then `python -m calibration.calibrate calibration/images --square-mm <measured>`
   writes `calibration/camera_params.json` and prints the reprojection error.
   Check it: `python -m calibration.undistort some_photo.jpg straight.jpg` and look at straight edges.
2. Put raw photos named `img_001.jpg` to `img_100.jpg` in `dataset/raw/`, then
   `python -m dataset.prepare dataset/raw dataset/images`. Names must match `dataset/splits/*.txt`.
3. Label `dataset/images` in CVAT or Label Studio with two classes created in this order: `object`, `reference`.
   Export COCO 1.0 polygons to `dataset/annotations.json`.
4. Measure the card and put the sizes in `measurement/reference.json`.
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
CPU: Intel Core i5-1235U (12 logical cores)  RAM: 15.7 GB  GPU: none  OS: Windows 11
Camera: OPPO F21 Pro, main camera, 1x, no filters  Resolution: 2080 x 4624 portrait (locked)

## Dataset
Object: matchbox. Images: 100 (train 70, val 20, test 10). Labelling tool: `dataset/label.py`, which proposes outlines by edge detection (86 of 100 found automatically) and I corrected each outline by hand; the 10 tilted photos in `dataset/tilt/` are separate. All photos taken by me.

## Weights
File: `models/weights/best.pt`  Link: ___  SHA-256: d0b5bac6ed54015458a838a8b0be828b8a97d96933b9ec493e44d31987c05efb (`certutil -hashfile models\weights\best.pt SHA256`). The file is 176 MB, over GitHub's 100 MB file limit, so it is not in the repo.

## Honest limits
- Ground truth was measured with a ruler, not a calliper, so absolute accuracy is only known to about 3 mm; the model's own spread is about 1 mm.
- Backgrounds are mostly one white sheet on one table, so other backgrounds are untested.
- The lock file pins the CPU build of torch; install with `pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu`.
