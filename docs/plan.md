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

## What changed from this plan
- **Calibration done twice.** The first set was WhatsApp copies at 960 x 1280, which did not match the 2080 x 4624 object photos. I took 25 new full-size photos in the same camera mode and recalibrated. The printed square measured 20 mm, not the 25.4 mm I first assumed, because the printer rescaled it. This does not affect focal length or distortion.
- **Ruler, not calliper.** I had no calliper. Ground truth is ruler readings (45 x 58 mm matchbox face), and the same ruler read the card 5% under standard, so the ground truth is the weaker side. I used the card's standard 85.6 x 54.0 mm as the scale.
- **Labelling tool.** I wrote `dataset/label.py`: edge detection proposes the outlines and I correct each one, instead of labelling from scratch in CVAT.
- **Object size.** The matchbox face measures about 45 x 58 mm, not the 50 x 36 mm guessed above.
- **Time.** The work took longer than 8 hours because I had to redo calibration and wait for CPU training (about 1.5 hours).
- **Targets missed.** MO-1 and MO-2 were both missed; see Objectives.

## Decision record
**Taken:** Mask R-CNN gives the object and card masks, the card's two sides each give a millimetres-per-pixel scale, and the system refuses when the two scales disagree by more than 3%, the masks are partly hidden, or confidence is under 0.8. Because the card is in every photo, one command works on any new photo.

**Rejected:** putting the object on the checkerboard and taking scale from the board squares, which would need no reference card. I rejected it because the board printed at 20 mm instead of 25.4 mm, so the squares cannot be trusted without measuring each print, and because the board would sit under the object and change the plane.

**What rejecting it cost:** the scale now depends on one more object that has to be measured and has to lie in the same plane as the matchbox. The matchbox top is higher than the card, which adds a small error, and the ruler uncertainty in the card size passes straight into every measurement.
