# Objectives

Targets are set before measuring. Results are filled in at the end from raw output.

| ID | Field | Entry |
|---|---|---|
| MO-1 | What is measured | Absolute error of reported width and height against ruler readings of the same matchbox (no calliper was available). |
| | How | Script compares system output with a hand-typed ground-truth CSV (`measurement/ground_truth.csv`), per instance. |
| | Target | Mean absolute error 1.0 mm or less, worst case 2.5 mm or less, over 10 or more instances. |
| | Conditions | Phone camera, locked settings, daylight, camera within 10 degrees of straight down, object and card in the same plane. |
| | Not included | Photos where the card or object is partly hidden, and tilt beyond 10 degrees. |
| | Result | Not met. Mean absolute error 2.80 mm, median 3.02 mm, worst 5.24 mm over 27 measured photos (3 of 30 refused), 30 held-out photos (val + test). Raw photos: mean 2.68 mm, worst 7.35 mm. The model is consistent (width SD 1.06 mm, height SD 1.16 mm) but sits about 3 mm above my ruler readings (45 x 58 mm; model 47.8 x 60.9 mm). The same ruler read the bank card as 51 x 81 mm, about 5% under the standard 54.0 x 85.6 mm, so the ruler is the weaker side; this cannot be proven without a calliper. Card scale used: 85.6 x 54.0 mm. Files: `measurement/results/accuracy_per_instance.csv`, `accuracy_summary.json`. |
| MO-2 | What is measured | Time from image file to printed millimetres, one command, CPU only. |
| | How | Run 5 times on the same image, report median and spread. |
| | Target | Median 5 s or less. |
| | Conditions | Same CPU, same image resolution as the test photos, model already on disk. |
| | Not included | First run after a cold disk cache. |
| | Result | Not met. Median 7.32 s (min 7.18, max 7.89 over 5 runs), i5-1235U CPU. Each run starts Python, imports torch, loads the model and reads a 9.6 MP photo; I did not profile which part dominates. |

## Model metrics (test split, reported once)
IoU 0.959 (mean of matched masks), mAP@0.5 1.00, mAP@0.5:0.95 0.965, precision 1.00, recall 1.00 (10 test photos, 20 instances, 0 missed). `measurement/results/test_metrics.json`

## Calibration
22 of 25 photos used, mean reprojection error 1.05 px (worst photo 2.25 px), printed square 20 mm.

Hardware: Intel Core i5-1235U (12 logical cores), 15.7 GB RAM, no GPU, Windows 11, OPPO F21 Pro main camera, 2080 x 4624 portrait.
