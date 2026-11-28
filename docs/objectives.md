# Objectives

Targets are set before measuring. Results are filled in at the end from raw output.

| ID | Field | Entry |
|---|---|---|
| MO-1 | What is measured | Absolute error of reported width and height against calliper readings of the same matchbox. |
| | How | Script compares system output with a hand-typed calliper CSV, per instance. |
| | Target | Mean absolute error 1.0 mm or less, worst case 2.5 mm or less, over 10 or more instances. |
| | Conditions | Phone camera, locked settings, daylight, camera within 10 degrees of straight down, object and card in the same plane. |
| | Not included | Photos where the card or object is partly hidden, and tilt beyond 10 degrees. |
| | Result | ___ |
| MO-2 | What is measured | Time from image file to printed millimetres, one command, CPU only. |
| | How | Run 5 times on the same image, report median and spread. |
| | Target | Median 5 s or less. |
| | Conditions | Same CPU, same image resolution as the test photos, model already on disk. |
| | Not included | First run after a cold disk cache. |
| | Result | ___ |

## Model metrics (test split, reported once)
IoU ___, mAP@0.5 ___, mAP@0.5:0.95 ___, precision ___, recall ___

## Calibration
Images ___, reprojection error ___ px.

Hardware: CPU ___, RAM ___, OS ___, camera ___, resolution ___.
