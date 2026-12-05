import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "result"
sys.path.insert(0, str(ROOT))

from src.damage_assessor.clip.predict import CLIP_MODELS
from src.evaluation import evaluate, get_dataset_images
from src.pipeline import BoxDamagePipeline


def main():
    parser = argparse.ArgumentParser(description="Evaluate box damage detection")
    parser.add_argument("--dataset", required=True, type=Path, help="Path to the YOLO dataset YAML")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test", help="Dataset split (default: test)")
    parser.add_argument("--route", choices=("single_yolo", "two_yolo", "clip"), default="clip",
                        help="Inference route (default: clip)")
    parser.add_argument("--clip-model", choices=CLIP_MODELS, default="adaptclip",
                        help="CLIP scoring model (default: adaptclip)")
    parser.add_argument("--threshold", type=float, help="Anomaly threshold, required for the CLIP route")
    parser.add_argument("--device", default=None, help="Inference device, e.g. cpu or cuda:0")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.7, help="YOLO NMS IoU threshold (default: 0.7)")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO input size (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="YOLO batch size (default: 16)")
    args = parser.parse_args()

    use_clip = args.route == "clip"
    if use_clip and args.threshold is None:
        parser.error("--threshold is required for --route clip")

    dataset = args.dataset.resolve()
    images = get_dataset_images(dataset, split=args.split)
    model = args.clip_model if use_clip else args.route
    print(f"Evaluating {model} | Split: {args.split} | Images: {len(images)}", flush=True)
    pipeline = BoxDamagePipeline(
        threshold=args.threshold, device=args.device,
        route="adaptclip" if use_clip else args.route, clip_model=args.clip_model,
    )
    inference = {"conf": args.conf, "iou": args.iou, "imgsz": args.imgsz, "batch": args.batch}
    results = pipeline.predict(images, **inference)
    metrics = evaluate(results, dataset, split=args.split)

    overall = {name: float(value) for name, value in metrics.results_dict.items()}
    metric_names = ("precision", "recall", "mAP50", "mAP50-95")
    per_class = {
        metrics.names[int(class_id)]: dict(zip(metric_names, map(float, metrics.box.class_result(index))))
        for index, class_id in enumerate(metrics.box.ap_class_index)
    }
    report = {
        "route": args.route,
        "clip_model": args.clip_model if use_clip else None,
        "threshold": args.threshold if use_clip else None,
        "dataset": str(dataset),
        "split": args.split,
        "images": len(images),
        "device": args.device,
        **inference,
        "overall": overall,
        "per_class": per_class,
    }
    content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    RESULT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = RESULT_DIR / f"{model}_{args.split}_{timestamp}.json"
    with output.open("x", encoding="utf-8") as file:
        file.write(content + "\n")

    print("\nOverall metrics:")
    for name, value in overall.items():
        print(f"  {name}: {value:.4f}")
    print("\nPer-class metrics (P, R, mAP50, mAP50-95):")
    for name, values in per_class.items():
        print(f"  {name}: " + ", ".join(f"{value:.4f}" for value in values.values()))
    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
