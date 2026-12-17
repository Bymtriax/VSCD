from pathlib import Path
import math

import numpy as np
from ultralytics import YOLO

from src.paths import WEIGHTS_DIR

DEFAULT_WEIGHTS = WEIGHTS_DIR / "box_detection" / "best.pt"
BOX_NAMES = {0: "box"}
DAMAGE_NAMES = {0: "Damaged", 1: "Normal"}


class BoxDetector:
    def __init__(self, weights=DEFAULT_WEIGHTS, *, device=None):
        weights = Path(weights).resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        self.model = YOLO(str(weights), task="detect")
        if self.model.names != BOX_NAMES:
            raise ValueError(f"Expected YOLO classes {BOX_NAMES}, got {self.model.names}")
        self.device = device

    def predict(self, image_paths, *, conf=0.25, iou=0.7, imgsz=640, batch=16):
        """Return one CPU YOLO Result for each input path or BGR array."""
        paths = [p if isinstance(p, np.ndarray) else str(Path(p).resolve()) for p in image_paths]
        if not paths:
            return []
        for path in paths:
            if isinstance(path, str) and not Path(path).is_file():
                raise FileNotFoundError(f"Image not found: {path}")
        if batch < 1:
            raise ValueError("batch must be positive")
        predictions = []
        for start in range(0, len(paths), batch):
            results = self.model.predict(
                source=paths[start:start + batch], conf=conf, iou=iou, imgsz=imgsz,
                batch=batch, device=self.device, augment=False, save=False, stream=True, verbose=False,
            )
            predictions.extend(result.cpu() for result in results)
        return predictions


def crop_boxes(result):
    """Return RGB crops in the same order as the Result boxes."""
    height, width = result.orig_img.shape[:2]
    crops = []
    for xyxy in result.boxes.xyxy.tolist():
        x1 = max(0, min(width, math.floor(xyxy[0])))
        y1 = max(0, min(height, math.floor(xyxy[1])))
        x2 = max(0, min(width, math.ceil(xyxy[2])))
        y2 = max(0, min(height, math.ceil(xyxy[3])))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid box in {result.path}: {xyxy}")
        crops.append(result.orig_img[y1:y2, x1:x2, ::-1].copy())
    return crops
