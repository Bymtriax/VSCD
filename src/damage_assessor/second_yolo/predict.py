from pathlib import Path

from ultralytics import YOLO

from src.Box_detection.predict import DAMAGE_NAMES


DEFAULT_WEIGHTS = Path(__file__).resolve().parents[3] / "Weights" / "yolo_classifier" / "best.pt"


class YoloCropClassifier:
    def __init__(self, weights=DEFAULT_WEIGHTS, *, device=None):
        weights = Path(weights).resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO classifier weights not found: {weights}")
        self.model = YOLO(str(weights))
        if self.model.task != "classify" or self.model.names != DAMAGE_NAMES:
            raise ValueError(
                f"Expected a YOLO classifier with classes {DAMAGE_NAMES}, got {self.model.task}, {self.model.names}"
            )
        self.device = device

    def predict(self, images, *, imgsz=640, batch=16):
        if batch < 1:
            raise ValueError("batch must be positive")
        crops = [image[:, :, ::-1].copy() for image in images]
        predictions = []
        for start in range(0, len(crops), batch):
            results = self.model.predict(
                source=crops[start:start + batch], imgsz=imgsz, device=self.device, save=False, verbose=False,
            )
            predictions.extend(
                (int(result.probs.top1), result.probs.data.tolist()) for result in results
            )
        return predictions
