# Definition of Done

Ticked at the end, each with a number or link. A box without evidence counts as unticked.

- [x] Calibration: reprojection error and image count reported (value: 1.05 px, images: 22 of 25)
- [x] Test split committed before training (commit: 4330f1b, `dataset/splits/`)
- [x] Dataset: 100 own images, undistorted, labelled (count: 100, tool: `dataset/label.py`, outlines proposed automatically then corrected by hand)
- [x] Model trained, test metrics reported once: IoU, mAP@0.5, mAP@0.5:0.95, precision, recall (see Objectives)
- [x] Command runs on a new image and prints width and height in mm (raw output: `measurement/results/cli_measured.txt`)
- [x] Handles object-not-found and reference-not-found (object-not-found: `measurement/results/cli_object_not_found.txt`, a checkerboard photo with neither object; reference-not-found: `measurement/results/cli_no_reference.txt`, `measurement/examples/no_card.jpg`)
- [x] Ground-truth table, 10+ instances, raw outputs saved (file: `measurement/results/accuracy_per_instance.csv`; ruler, not calliper)
- [x] Raw vs undistorted errors side by side (file: `measurement/results/accuracy_summary.json`)
- [x] MO-1 and MO-2 met, or missed with the reason written down (both missed; reasons in Objectives)
- [x] One breaking condition measured (condition: camera tilt; all 10 tilted photos refused, `measurement/results/tilt/`)
- [x] Refusal threshold and its cost in refused images (min confidence 0.8, card sides 3%, fill 90%; 3 of 30 held-out photos refused, and sweeping confidence 0.5 to 0.95 changes nothing because the card-side and fill checks cause the refusals)
- [x] Weights SHA-256 in README, seed, versions and config pinned
- [x] Hardware, camera model and resolution stated
- [x] Everything not finished is listed here: weights download link; PR link and Loom link; ruler instead of calliper; one object and mostly one background
