import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms

from .method.adaclip import AdaCLIP
from .method.custom_clip import create_model, get_model_config, image_transform


class AdaCLIPAssessor:
    def __init__(self, weights, *, backbone, device):
        self.device = device
        torch.manual_seed(111)
        name = "ViT-L-14-336"
        size = 518
        config = get_model_config(name)
        vision = config["vision_cfg"]
        step = vision["layers"] // 4
        frozen = create_model(name, size, pretrained="openai", backbone_path=str(backbone)).to(device).eval()
        self.model = AdaCLIP(
            freeze_clip=frozen,
            text_channel=config["embed_dim"],
            visual_channel=vision["width"],
            prompting_length=5,
            prompting_depth=4,
            prompting_branch="VL",
            prompting_type="SD",
            use_hsf=True,
            k_clusters=20,
            output_layers=[step * i for i in range(1, 5)],
            device=device,
            image_size=size,
        ).to(device).eval()
        checkpoint = torch.load(str(weights), map_location="cpu", weights_only=True)
        state = {key.removeprefix("clip_model."): value for key, value in checkpoint.items()}
        incompatible = self.model.load_state_dict(state, strict=False)
        if not state or incompatible.unexpected_keys:
            raise ValueError(f"Invalid AdaCLIP checkpoint: {weights}")
        self.model.HSF.cluster_performer.set_params(random_state=np.random.RandomState(111))
        self.preprocess = image_transform(size, is_train=False, mean=frozen.visual.image_mean,
                                          std=frozen.visual.image_std)
        self.preprocess.transforms[0] = transforms.Resize(
            (size, size), interpolation=transforms.InterpolationMode.BICUBIC, max_size=None,
        )
        self.preprocess.transforms[1] = transforms.CenterCrop((size, size))

    @torch.no_grad()
    def predict(self, images, *, return_heatmaps=False):
        scores, heatmaps = [], []
        for image in images:
            tensor = self.preprocess(Image.fromarray(image).convert("RGB")).unsqueeze(0).to(self.device)
            anomaly_map, score = self.model(tensor, ["box"], aggregation=True)
            scores.append(float(score[0].item()))
            if return_heatmaps:
                heatmaps.append(gaussian_filter(anomaly_map[0].float().cpu().numpy(), sigma=4))
        return (scores, heatmaps) if return_heatmaps else scores
