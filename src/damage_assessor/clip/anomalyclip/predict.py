import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms

from . import AnomalyCLIP_lib
from .AnomalyCLIP_lib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from .AnomalyCLIP_lib.transform import image_transform
from .prompt_ensemble import AnomalyCLIP_PromptLearner


class AnomalyCLIPAssessor:
    def __init__(self, weights, *, backbone, device):
        self.device = device
        self.image_size = 518
        torch.manual_seed(111)
        params = {
            "Prompt_length": 12,
            "learnabel_text_embedding_depth": 9,
            "learnabel_text_embedding_length": 4,
        }
        self.model, _ = AnomalyCLIP_lib.load(str(backbone), device=device, design_details=params)
        learner = AnomalyCLIP_PromptLearner(self.model.to("cpu"), params)
        checkpoint = torch.load(str(weights), map_location="cpu", weights_only=True)
        learner.load_state_dict(checkpoint["prompt_learner"])
        learner.to(device).eval()
        self.model.to(device).eval()
        self.model.visual.DAPM_replace(DPAM_layer=20)
        self.preprocess = image_transform(
            self.image_size, is_train=False, mean=OPENAI_DATASET_MEAN, std=OPENAI_DATASET_STD,
        )
        size = (self.image_size, self.image_size)
        self.preprocess.transforms[0] = transforms.Resize(
            size, interpolation=transforms.InterpolationMode.BICUBIC, max_size=None, antialias=None,
        )
        self.preprocess.transforms[1] = transforms.CenterCrop(size)
        with torch.no_grad():
            prompts, tokens, compound = learner(cls_id=None)
            text = self.model.encode_text_learn(prompts, tokens, compound).float()
            text = torch.stack(torch.chunk(text, dim=0, chunks=2), dim=1)
            self.text = text / text.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def predict(self, images, *, return_heatmaps=False):
        scores, heatmaps = [], []
        for image in images:
            tensor = self.preprocess(Image.fromarray(image).convert("RGB")).unsqueeze(0).to(self.device)
            features, patches = self.model.encode_image(tensor, [6, 12, 18, 24], DPAM_layer=20)
            features = features / features.norm(dim=-1, keepdim=True)
            score = ((features @ self.text.permute(0, 2, 1)) / 0.07).softmax(-1)[0, 0, 1]
            scores.append(float(score.item()))
            if return_heatmaps:
                maps = []
                for patch in patches:
                    patch = patch / patch.norm(dim=-1, keepdim=True)
                    similarity, _ = AnomalyCLIP_lib.compute_similarity(patch, self.text[0])
                    similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity[:, 1:, :], self.image_size)
                    maps.append((similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2)
                anomaly_map = torch.stack(maps).sum(dim=0)[0].cpu().numpy()
                heatmaps.append(gaussian_filter(anomaly_map, sigma=4))
        return (scores, heatmaps) if return_heatmaps else scores
