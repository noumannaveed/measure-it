"""Segment, find the reference, convert pixels to millimetres, decide whether to trust the number."""
import textwrap
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from inference.geometry import fit_rect, object_size_mm, scale_mm_per_px

OBJECT, REFERENCE = 1, 2
DETECTION_FLOOR = 0.3  # below this a class counts as not found at all


@dataclass
class Thresholds:
    min_confidence: float = 0.8  # lowest mask score of object and reference we accept
    max_scale_disagreement: float = 0.03  # the card's two sides may disagree by 3 percent
    min_fill: float = 0.9  # mask must fill 90 percent of its rotated rectangle


@dataclass
class Result:
    status: str  # ok, object_not_found, reference_not_found or untrusted
    reason: str = ""
    width_mm: float = 0.0
    height_mm: float = 0.0
    confidence: float = 0.0
    object_score: float = 0.0
    reference_score: float = 0.0
    scale_disagreement: float = 0.0
    min_fill: float = 0.0
    object_rect: object = None
    reference_rect: object = None
    object_mask: object = None
    reference_mask: object = None


def best_instance(output, label, mask_threshold):
    mine = (output["labels"] == label) & (output["scores"] >= DETECTION_FLOOR)
    if not mine.any():
        return None
    index = torch.nonzero(mine)[0, 0]  # torchvision sorts detections by score
    return float(output["scores"][index]), (output["masks"][index, 0] >= mask_threshold).numpy()


@torch.no_grad()
def measure(model, image_bgr, reference_mm, config):
    """Measure without deciding. The caller undistorts first, or does not, to show what that is worth."""
    tensor = torch.from_numpy(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
    output = model([tensor])[0]
    obj = best_instance(output, OBJECT, config["mask_threshold"])
    ref = best_instance(output, REFERENCE, config["mask_threshold"])
    if obj is None:
        return Result("object_not_found", "no object mask above the detection floor")
    if ref is None:
        return Result("reference_not_found", "no reference mask above the detection floor", object_score=obj[0])
    obj_rect, ref_rect = fit_rect(obj[1]), fit_rect(ref[1])
    scale, disagreement = scale_mm_per_px(ref_rect, reference_mm)
    width, height = object_size_mm(obj_rect, scale)
    return Result(
        "ok", width_mm=width, height_mm=height, confidence=min(obj[0], ref[0]),
        object_score=obj[0], reference_score=ref[0], scale_disagreement=disagreement,
        min_fill=min(obj_rect.fill, ref_rect.fill), object_rect=obj_rect, reference_rect=ref_rect,
        object_mask=obj[1], reference_mask=ref[1],
    )


def decide(result, limits):
    """Return the result unchanged if it can be trusted, otherwise a copy marked untrusted."""
    if result.status != "ok":
        return result
    reasons = []
    if result.confidence < limits.min_confidence:
        reasons.append(f"confidence {result.confidence:.2f} below {limits.min_confidence}")
    if result.scale_disagreement > limits.max_scale_disagreement:
        reasons.append(f"reference sides disagree by {result.scale_disagreement:.1%}: tilted plane or hidden card")
    if result.min_fill < limits.min_fill:
        reasons.append(f"mask fills {result.min_fill:.0%} of its rectangle: partly hidden")
    if not reasons:
        return result
    return Result(**{**result.__dict__, "status": "untrusted", "reason": "; ".join(reasons)})


def draw_overlay(image_bgr, result):
    canvas = image_bgr.copy()
    for mask, color in ((result.object_mask, (0, 200, 0)), (result.reference_mask, (200, 120, 0))):
        if mask is not None:
            canvas[mask] = (0.5 * canvas[mask] + 0.5 * np.array(color)).astype(np.uint8)
    for rect in (result.object_rect, result.reference_rect):
        if rect is not None:
            cv2.polylines(canvas, [rect.box.astype(np.int32)], True, (255, 255, 255), 2)
    text = (f"{result.width_mm:.1f} x {result.height_mm:.1f} mm  conf {result.confidence:.2f}"
            if result.status == "ok" else f"{result.status}: {result.reason}")
    scale = canvas.shape[1] / 1000
    for line, row in zip(textwrap.wrap(text, 50), range(10)):
        origin = (20, int(50 * scale) + int(row * 45 * scale))
        cv2.putText(canvas, line, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 6)
        cv2.putText(canvas, line, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    return canvas
