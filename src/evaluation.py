from pathlib import Path
import os

import numpy as np
import torch
from PIL import Image
from ultralytics.data.utils import IMG_FORMATS, check_det_dataset, exif_size, img2label_paths
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.ops import xywh2xyxy


def _load_dataset(dataset, split):
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be 'train', 'val' or 'test'")
    dataset = Path(dataset)
    if dataset.suffix.lower() not in {".yaml", ".yml"} or not dataset.is_file():
        raise ValueError("dataset must be an existing YOLO dataset YAML file")
    data = check_det_dataset(str(dataset), autodownload=False, split=split)
    names = {int(key): str(value) for key, value in data["names"].items()}
    if {key: value.lower() for key, value in names.items()} != {0: "damaged", 1: "normal"}:
        raise ValueError("Expected dataset classes 0: Damaged and 1: Normal")

    sources = data[split] if isinstance(data[split], list) else [data[split]]
    images = []
    for source in sources:
        path = Path(source)
        if path.is_dir():
            images.extend(p for p in path.rglob("*") if p.is_file() and p.suffix[1:].lower() in IMG_FORMATS)
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    images.append(path.parent / line[2:] if line.startswith("./") else Path(line))
        else:
            raise FileNotFoundError(f"Dataset image source not found: {path}")
    images = sorted(Path(image).resolve() for image in images if Path(image).suffix[1:].lower() in IMG_FORMATS)
    if not images:
        raise ValueError(f"No images found in dataset split: {split}")
    if any(not image.is_file() for image in images):
        raise FileNotFoundError("Dataset split contains missing image files")
    if len({_path_key(image) for image in images}) != len(images):
        raise ValueError("Dataset split contains duplicate image paths")
    return images, names


def _path_key(path):
    return os.path.normcase(str(Path(path).resolve()))


def get_dataset_images(dataset, *, split="test"):
    images, _ = _load_dataset(dataset, split)
    return images


def evaluate(results, dataset, *, split="test"):
    images, names = _load_dataset(dataset, split)
    predictions = {}
    for result in results:
        path = _path_key(result.path)
        if path in predictions:
            raise ValueError(f"Duplicate prediction for image: {result.path}")
        if {int(key): str(value).lower() for key, value in result.names.items()} != {0: "damaged", 1: "normal"}:
            raise ValueError(f"Expected classified Damaged/Normal results: {result.path}")
        predictions[path] = result
    expected = {_path_key(image) for image in images}
    if set(predictions) != expected:
        missing = len(expected - predictions.keys())
        extra = len(predictions.keys() - expected)
        raise ValueError(f"Prediction images do not match the dataset: {missing} missing, {extra} extra")

    validator = DetectionValidator(save_dir=Path.cwd())
    validator.metrics.names = names
    for image, label_path in zip(images, img2label_paths(images)):
        result = predictions[_path_key(image)]
        with Image.open(image) as source:
            width, height = exif_size(source)
        if tuple(result.orig_shape) != (height, width):
            raise ValueError(f"Image size does not match dataset label: {result.path}")

        label_path = Path(label_path)
        rows = []
        if label_path.is_file():
            rows = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if any(len(row) != 5 for row in rows):
            raise ValueError(f"Expected YOLO detection labels in {label_path}")
        labels = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
        if labels.size and (
            not np.isfinite(labels).all() or labels[:, 1:].min() < -0.01 or labels[:, 1:].max() > 1.01
            or not np.isin(labels[:, 0], [0, 1]).all()
        ):
            raise ValueError(f"Invalid YOLO detection labels in {label_path}")
        if len(labels):
            _, unique = np.unique(labels, axis=0, return_index=True)
            labels = labels[unique]
        target_cls = labels[:, 0]
        target_xywh = torch.as_tensor(labels[:, 1:], dtype=torch.float32)
        target_boxes = xywh2xyxy(target_xywh) * torch.tensor([width, height, width, height])
        ground_truth = {"bboxes": target_boxes, "cls": torch.as_tensor(target_cls)}
        prediction = {
            "bboxes": result.boxes.xyxy.cpu(),
            "conf": result.boxes.conf.cpu(),
            "cls": result.boxes.cls.cpu(),
        }
        validator.metrics.update_stats({
            **validator._process_batch(prediction, ground_truth),
            "target_cls": target_cls,
            "target_img": np.unique(target_cls),
            "conf": prediction["conf"].numpy(),
            "pred_cls": prediction["cls"].numpy(),
            "im_name": Path(result.path).name,
        })
    validator.metrics.process()
    return validator.metrics
