from pathlib import Path

import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms

from src.paths import LOCAL_ROOT, WEIGHTS_DIR
from .adaptcliplib import TextualAdapter, VisualAdapter, fusion_fun, load
from .adaptcliplib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from .adaptcliplib.transform import image_transform


DEFAULT_WEIGHTS = WEIGHTS_DIR / "adaptclip" / "epoch_15.pth"
DEFAULT_BACKBONE = Path.home() / ".cache" / "clip" / "ViT-L-14-336px.pt"


def _clip_backbone_path():
    env_file = LOCAL_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "CLIP_BACKBONE_PATH" and value.strip():
                return LOCAL_ROOT / Path(value.strip()).expanduser()
    return DEFAULT_BACKBONE


class DamageAssessor:
    def __init__(self, weights=DEFAULT_WEIGHTS, *, backbone=None, device=None):
        weights = Path(weights).expanduser().resolve()
        backbone = (_clip_backbone_path() if backbone is None else Path(backbone)).expanduser().resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"AdaptCLIP weights not found: {weights}")
        if not backbone.is_file():
            raise FileNotFoundError(f"CLIP backbone not found: {backbone}")
        device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.device = device
        torch.manual_seed(10)
        self.model, _ = load(str(backbone), device=self.device)
        self.model.visual.DAPM_replace(DPAM_layer=20)
        self.textual = TextualAdapter(self.model.to("cpu"), 518, 12)
        self.visual = VisualAdapter(518, 14, input_dim=768, reduction=4)
        checkpoint = torch.load(str(weights), map_location="cpu", weights_only=True)
        self.textual.load_state_dict(checkpoint["textual_learner"])
        self.visual.load_state_dict(checkpoint["visual_learner"])
        self.model.to(self.device).eval()
        self.textual.to(self.device).eval()
        self.visual.to(self.device).eval()
        self.preprocess = image_transform(518, is_train=False, mean=OPENAI_DATASET_MEAN, std=OPENAI_DATASET_STD)
        self.preprocess.transforms[0] = transforms.Resize(
            size=(518, 518), interpolation=transforms.InterpolationMode.BICUBIC,
            max_size=None, antialias=None,
        )
        self.preprocess.transforms[1] = transforms.CenterCrop(size=(518, 518))
        with torch.no_grad():
            self.textual.prepare_static_text_feature(self.model)
            prompts, tokens = self.textual()
            self.learned_text = self.model.encode_text_learn(prompts, tokens).float()

    def predict(self, images, *, return_heatmaps=False):
        """Return scores for RGB NumPy crops; optionally return heatmaps as well."""
        scores, heatmaps = [], []
        with torch.no_grad():
            for image in images:
                tensor = self.preprocess(Image.fromarray(image).convert("RGB")).unsqueeze(0).to(self.device)
                features, patches = self.model.encode_image(tensor, [6, 12, 18, 24], DPAM_layer=20)
                visual_score, visual_map = self.visual(features, patches, self.textual.static_text_features)
                text_score, text_map = self.textual.compute_global_local_score(features, patches, self.learned_text)
                anomaly_map = fusion_fun([visual_map[:, 1], text_map[:, 1]], fusion_type="average_mean")
                anomaly_map = gaussian_filter(anomaly_map[0].cpu().numpy(), sigma=4)
                score = fusion_fun(
                    [visual_score.softmax(-1)[:, 1], text_score.softmax(-1)[:, 1],
                     torch.tensor([anomaly_map.max()], device=self.device)],
                    fusion_type="average_mean",
                )
                scores.append(float(score[0].item()))
                if return_heatmaps:
                    heatmaps.append(anomaly_map)
        return (scores, heatmaps) if return_heatmaps else scores
