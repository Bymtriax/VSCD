from copy import copy
import math
from time import perf_counter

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

    def predict(self, image_paths, *, conf=0.25, iou=0.7, imgsz=640, batch=16, return_heatmaps=False, threshold=None):
        threshold = self.threshold if threshold is None else threshold
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        start = perf_counter()
        results = self.detector.predict(image_paths, conf=conf, iou=iou, imgsz=imgsz, batch=batch)
        detection_ms = (perf_counter() - start) * 1000
        classified = []
        for result in results:
            crops = crop_boxes(result)
            start = perf_counter()
            predictions = self.assessor.predict(crops, return_heatmaps=return_heatmaps)
            assessment_ms = (perf_counter() - start) * 1000
            scores, heatmaps = predictions if return_heatmaps else (predictions, None)
            if len(scores) != len(result.boxes):
                raise ValueError("The number of scores must match the number of boxes")
            if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
                raise ValueError("Anomaly scores must be finite numbers between 0 and 1")
            classes = [0 if score > threshold else 1 for score in scores]
            updated = _with_damage_classes(result, classes)
            updated.timing_ms = {"yolo_batch": detection_ms, "adaptclip": assessment_ms}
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
