import argparse
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.damage_assessor.clip.predict import CLIP_MODELS
from src.pipeline import BoxDamagePipeline


def main():
    parser = argparse.ArgumentParser(description="Detect boxes and classify damage")
    parser.add_argument("images", nargs="+", help="Paths to one or more images")
    parser.add_argument("--route", choices=("single_yolo", "two_yolo", "clip"), default="clip",
                        help="Inference route (default: clip)")
    parser.add_argument("--clip-model", choices=CLIP_MODELS, default="adaptclip", help="CLIP scoring model (default: adaptclip)")
    parser.add_argument("--threshold", type=float, help="Anomaly threshold, required for the CLIP route")
    parser.add_argument("--device", default=None, help="Inference device, e.g. cpu or cuda:0")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.7, help="YOLO NMS IoU threshold (default: 0.7)")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO input size (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="YOLO batch size (default: 16)")
    args = parser.parse_args()

    if args.route == "clip" and args.threshold is None:
        parser.error("--threshold is required for --route clip")

    pipeline = BoxDamagePipeline(
        threshold=args.threshold, device=args.device,
        route="adaptclip" if args.route == "clip" else args.route, clip_model=args.clip_model,
    )
    results = pipeline.predict(args.images, conf=args.conf, iou=args.iou, imgsz=args.imgsz, batch=args.batch)
    try:
        for result in results:
            title = f"VSCD - {Path(result.path).name}"
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            height, width = result.orig_shape
            scale = min(1.0, 1200 / width, 900 / height)
            cv2.resizeWindow(title, max(1, round(width * scale)), max(1, round(height * scale)))
            cv2.imshow(title, result.plot())
            while cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
                if cv2.waitKey(100) & 0xFF == 27:
                    break
            cv2.destroyWindow(title)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
