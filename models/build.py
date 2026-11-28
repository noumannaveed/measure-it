"""Mask R-CNN with a pretrained ResNet50-FPN, two foreground classes: object and reference.

Chosen over YOLO (not allowed) and over a semantic model (DeepLab, SegFormer): it returns one
mask per instance with a confidence, so the object and the reference card are told apart and
mAP is defined directly. Cost: it is slow on CPU, so images are shrunk to config min_size.
"""
import json
from pathlib import Path

import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

CONFIG_PATH = Path(__file__).with_name("config.json")
NUM_CLASSES = 3  # background, object, reference


def load_config():
    return json.loads(CONFIG_PATH.read_text())


def build_model(config, pretrained):
    """pretrained=True starts from COCO weights for training; False builds the bare network to load our own."""
    model = maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
        weights_backbone=None,
        min_size=config["min_size"],
        max_size=config["max_size"],
        trainable_backbone_layers=config["trainable_backbone_layers"] if pretrained else None,
    )
    box_in = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(box_in, NUM_CLASSES)
    mask_in = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_in, 256, NUM_CLASSES)
    return model


def load_trained(config, weights_path=None):
    model = build_model(config, pretrained=False)
    model.load_state_dict(torch.load(weights_path or config["weights_path"], map_location="cpu"))
    return model.eval()
