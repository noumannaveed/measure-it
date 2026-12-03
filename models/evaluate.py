"""Mask metrics on a split: mask IoU, mAP@0.5, mAP@0.5:0.95, precision, recall.

Usage: python -m models.evaluate --split val
       python -m models.evaluate --split test --final     (once, after the checkpoint is chosen)
"""
import argparse
import json
from pathlib import Path

import torch
from torchmetrics.detection import MeanAveragePrecision

from dataset.coco_dataset import CLASS_NAMES, CocoSplit
from models.build import load_config, load_trained


def mask_iou_matrix(pred, true):
    pred, true = pred.flatten(1).float(), true.flatten(1).float()
    inter = pred @ true.T
    union = pred.sum(1)[:, None] + true.sum(1)[None, :] - inter
    return inter / union.clamp(min=1)


def match(pred_masks, pred_labels, true_masks, true_labels):
    """Greedy one-to-one matching at IoU 0.5 within each class. Returns (tp, fp, fn, matched IoUs)."""
    tp = fp = 0
    ious, used = [], set()
    if len(pred_masks) and len(true_masks):
        table = mask_iou_matrix(pred_masks, true_masks)
    for i in range(len(pred_masks)):
        best, best_iou = None, 0.5
        for j in range(len(true_masks)):
            if j in used or true_labels[j] != pred_labels[i]:
                continue
            if table[i, j] >= best_iou:
                best, best_iou = j, float(table[i, j])
        if best is None:
            fp += 1
        else:
            tp += 1
            used.add(best)
            ious.append(best_iou)
    return tp, fp, len(true_masks) - len(used), ious


@torch.no_grad()
def compute_metrics(model, dataset, config):
    model.eval()
    ap = MeanAveragePrecision(iou_type="segm")
    tp = fp = fn = 0
    ious = []
    for image, target in dataset:
        out = model([image])[0]
        keep = out["scores"] >= config["score_threshold"]
        masks = (out["masks"][keep, 0] >= config["mask_threshold"])
        labels, scores = out["labels"][keep], out["scores"][keep]
        ap.update(
            [{"masks": masks, "scores": scores, "labels": labels}],
            [{"masks": target["masks"].bool(), "labels": target["labels"]}],
        )
        t, f, n, matched = match(masks, labels.tolist(), target["masks"].bool(), target["labels"].tolist())
        tp, fp, fn = tp + t, fp + f, fn + n
        ious += matched
    result = ap.compute()
    return {
        "images": len(dataset),
        "mask_iou_mean_of_matched": sum(ious) / len(ious) if ious else 0.0,
        "mAP_50": float(result["map_50"]),
        "mAP_50_95": float(result["map"]),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "classes": CLASS_NAMES,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--final", action="store_true", help="required for the test split")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("the test split is evaluated once, at the end: pass --final")

    config = load_config()
    torch.manual_seed(config["seed"])
    data = CocoSplit(config["images_dir"], config["annotations"], args.split)
    metrics = compute_metrics(load_trained(config), data, config)
    text = json.dumps(metrics, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
