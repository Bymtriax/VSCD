from pathlib import Path

from src.Box_detection.predict import DAMAGE_NAMES, BoxDetector


DEFAULT_WEIGHTS = Path(__file__).resolve().parents[3] / "Weights" / "damage_baseline" / "best.pt"


class SingleYoloDetector(BoxDetector):
    def __init__(self, weights=DEFAULT_WEIGHTS, *, device=None):
        super().__init__(weights, device=device, expected_names=DAMAGE_NAMES)
