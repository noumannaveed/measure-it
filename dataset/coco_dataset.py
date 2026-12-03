"""Load images and COCO polygon masks (exported from CVAT or Label Studio) for a split.

Classes: 1 = object (matchbox), 2 = reference (bank card).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset.prepare import SPLITS

CLASS_NAMES = {1: "object", 2: "reference"}


class CocoSplit(torch.utils.data.Dataset):
    def __init__(self, images_dir, annotations_path, split):
        coco = json.loads(Path(annotations_path).read_text())
        wanted = set((SPLITS / f"{split}.txt").read_text().split())
        self.images_dir = Path(images_dir)
        self.images = [i for i in coco["images"] if Path(i["file_name"]).stem in wanted]
        by_image = {}
        for ann in coco["annotations"]:
            by_image.setdefault(ann["image_id"], []).append(ann)
        self.annotations = by_image
        missing = wanted - {Path(i["file_name"]).stem for i in self.images}
        if missing:
            raise ValueError(f"{len(missing)} {split} images have no entry in {annotations_path}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        image = cv2.cvtColor(cv2.imread(str(self.images_dir / Path(info["file_name"]).name)), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        masks, labels = [], []
        for ann in self.annotations.get(info["id"], []):
            mask = np.zeros((h, w), np.uint8)
            for polygon in ann["segmentation"]:
                cv2.fillPoly(mask, [np.round(np.array(polygon).reshape(-1, 2)).astype(np.int32)], 1)
            masks.append(mask)
            labels.append(ann["category_id"])
        boxes = []
        for mask in masks:
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "masks": torch.from_numpy(np.stack(masks)) if masks else torch.zeros((0, h, w), dtype=torch.uint8),
        }
        return torch.from_numpy(image).permute(2, 0, 1).float() / 255, target
