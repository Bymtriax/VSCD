from copy import copy
import math

import torch
from ultralytics.engine.results import Boxes

from src.Box_detection.predict import DAMAGE_NAMES, BoxDetector, crop_boxes
from src.damage_assessor.second_yolo.predict import YoloCropClassifier
from src.damage_assessor.single_yolo.predict import SingleYoloDetector


class BoxDamagePipeline:
    def __init__(self, threshold=None, *, device=None, route="adaptclip", clip_model="adaptclip"):
        if route == "adaptclip":
            if threshold is None or not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("threshold must be a finite number between 0 and 1 for CLIP")

            from src.damage_assessor.clip.predict import DamageAssessor

            self.threshold = threshold
            self.detector = BoxDetector(device=device)
            self.assessor = DamageAssessor(device=device, clip_model=clip_model)
        elif route == "two_yolo":
            self.detector = BoxDetector(device=device)
            self.assessor = YoloCropClassifier(device=device)
        elif route == "single_yolo":
            self.detector = SingleYoloDetector(device=device)
        else:
            raise ValueError("route must be 'adaptclip', 'two_yolo', or 'single_yolo'")
        self.route = route

    def predict(self, image_paths, *, conf=0.25, iou=0.7, imgsz=640, batch=16, return_heatmaps=False):
        if return_heatmaps and self.route != "adaptclip":
            raise ValueError("Heatmaps are available only for the CLIP route")

        results = self.detector.predict(image_paths, conf=conf, iou=iou, imgsz=imgsz, batch=batch)
        if self.route == "single_yolo":
            return results

        classified = []
        for result in results:
            crops = crop_boxes(result)
            if self.route == "two_yolo":
                predictions = self.assessor.predict(crops, batch=batch)
                if len(predictions) != len(result.boxes):
                    raise ValueError("The number of classifier predictions must match the number of boxes")
                updated = _with_damage_classes(result, [cls for cls, _ in predictions])
                updated.class_probabilities = [probabilities for _, probabilities in predictions]
            else:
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
