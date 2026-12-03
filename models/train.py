"""Fine-tune Mask R-CNN on the train split, pick the checkpoint by validation mask mAP@0.5.

Usage: python -m models.train
The test split is never loaded here.
"""
import csv
import random
from pathlib import Path

import numpy as np
import torch

from dataset.coco_dataset import CocoSplit
from models.build import build_model, load_config
from models.evaluate import compute_metrics


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def random_flip(image, target):
    if random.random() < 0.5:
        image, target["masks"] = image.flip(-1), target["masks"].flip(-1)
        w = image.shape[-1]
        x1, x2 = target["boxes"][:, 0].clone(), target["boxes"][:, 2].clone()
        target["boxes"][:, 0], target["boxes"][:, 2] = w - x2, w - x1
    return image, target


def main():
    config = load_config()
    seed_everything(config["seed"])
    train = CocoSplit(config["images_dir"], config["annotations"], "train")
    val = CocoSplit(config["images_dir"], config["annotations"], "val")
    model = build_model(config, pretrained=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params, lr=config["learning_rate"], momentum=config["momentum"], weight_decay=config["weight_decay"]
    )
    loader = torch.utils.data.DataLoader(
        train, batch_size=config["batch_size"], shuffle=True, collate_fn=lambda b: tuple(zip(*b)),
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    weights_path = Path(config["weights_path"])
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    best = (-1.0, -1.0)
    with open(config["log_path"], "w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_loss", "val_mAP_50", "val_mAP_50_95"])
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            losses = []
            for images, targets in loader:
                batch = [random_flip(i, dict(t)) for i, t in zip(images, targets)]
                loss = sum(model([i for i, _ in batch], [t for _, t in batch]).values())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss))
            metrics = compute_metrics(model, val, config)
            writer.writerow([epoch, sum(losses) / len(losses), metrics["mAP_50"], metrics["mAP_50_95"]])
            log.flush()
            print(f"epoch {epoch}: loss {sum(losses) / len(losses):.3f} val mAP50 {metrics['mAP_50']:.3f}")
            score = (metrics["mAP_50"], metrics["mAP_50_95"])
            if score > best:
                best = score
                torch.save(model.state_dict(), weights_path)


if __name__ == "__main__":
    main()
