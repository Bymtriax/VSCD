from copy import copy
import math

import torch
from ultralytics.engine.results import Boxes

from src.assessor import DamageAssessor
from src.detector import DAMAGE_NAMES, BoxDetector, crop_boxes


DEFAULT_THRESHOLD = 0.7459690272808075


class BoxDamagePipeline:
    def __init__(self, threshold=DEFAULT_THRESHOLD, *, device=None):
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be a finite number between 0 and 1")
        self.threshold = threshold
        self.detector = BoxDetector(device=device)
        self.assessor = DamageAssessor(device=device)

    def predict(self, image_paths, *, conf=0.25, iou=0.7, imgsz=640, batch=16, return_heatmaps=False):
        results = self.detector.predict(image_paths, conf=conf, iou=iou, imgsz=imgsz, batch=batch)
        classified = []
        for result in results:
            crops = crop_boxes(result)
            predictions = self.assessor.predict(crops, return_heatmaps=return_heatmaps)
            scores, heatmaps = predictions if return_heatmaps else (predictions, None)
            if len(scores) != len(result.boxes):
                raise ValueError("The number of scores must match the number of boxes")
            if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
                raise ValueError("Anomaly scores must be finite numbers between 0 and 1")
            classes = [0 if score > self.threshold else 1 for score in scores]
            updated = _with_damage_classes(result, classes)
            updated.anomaly_scores = scores
            if return_heatmaps:
                updated.anomaly_heatmaps = heatmaps
            classified.append(updated)
        return classified


def _with_damage_classes(result, classes):
    updated = copy(result)
    data = result.boxes.data.clone()
    data[:, -1] = torch.tensor(classes, device=data.device, dtype=data.dtype)
    updated.boxes = Boxes(data, result.orig_shape)
    updated.names = DAMAGE_NAMES.copy()
    return updated
