# Plan

Written before any code. Budget: 8 hours of work, submission due Mon 30 Nov 2026.

## Choices already made
- **Object:** a matchbox, about 50 x 36 mm. Rigid, flat, cheap, easy to photograph in many poses. Small enough that a pixel error shows up in millimetres.
- **Reference object:** a bank card lying in the same plane. Measured with a calliper, not trusted at 85.60 x 53.98 mm.
- **Camera:** my phone, focus, zoom and resolution locked before calibration and never changed.
- **Hardware:** CPU only, no GPU. This drives the model choice below.
- **Model:** torchvision Mask R-CNN with a pretrained backbone, fine-tuned on my own images. Instance masks give mAP directly. Not Ultralytics YOLO, not Roboflow.
- **Labelling:** CVAT or Label Studio, COCO polygon export.

## Order and time
| Step | Hours | Work |
|---|---|---|
| 1 | 0.5 | This Plan, Definition of Done, Objectives, split lists. Commit first. |
| 2 | 1.0 | Calibration with a printed 9x7 checkerboard, 20+ photos, OpenCV. Save parameters, report reprojection error. |
| 3 | 1.5 | Photograph 100 images, undistort, label. |
| 4 | 2.0 | Train on CPU at reduced resolution, run in the background. Evaluate once on test. |
| 5 | 1.5 | One-command inference, calliper table on 10+ instances, raw vs undistorted. |
| 6 | 1.0 | One breaking condition (camera tilt), refusal threshold, speed target. |
| 7 | 0.5 | Docs, PR, Loom. |

## Split
The 70 / 20 / 10 split is fixed by file name before any photo exists: img_001 to img_100, shuffled with seed 20261129. Lists are in dataset/splits/. I photograph and name images to match. Test images are used once, at the end.

## Decided to skip
- Pretrained segmentation weights fine-tuned on anything but my own images.
- Hyperparameter search. One config, one seed.
- Multiple objects or a second reference object.

## Decision record
To be completed if I reach item 10.
