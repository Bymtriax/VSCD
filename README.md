# VSCD

YOLO detects cardboard boxes. AdaptCLIP scores each RGB crop. Scores above the threshold indicate damage. The default threshold (0.7459690272808075) was selected on the project validation set.

## Setup

Use Python 3.11. The pinned PyTorch builds target CUDA 13.0.

```powershell
python -m pip install -r requirements.txt
```

Use the sibling folder `../VSCD_local/` if present, otherwise use the project root. Place these files under that directory.

- `Weights/box_detection/best.pt` for YOLO
- `Weights/adaptclip/epoch_15.pth` for AdaptCLIP
- Optional `.env` with `CLIP_BACKBONE_PATH=D:/models/ViT-L-14-336px.pt`. Relative paths resolve from this directory. The default is `~/.cache/clip/ViT-L-14-336px.pt`.

## Predict

```powershell
python predict.py "D:\images\box.jpg"
python predict.py "D:\images\box.jpg" --threshold 0.75 --device cuda:0
```

Pass one or more images. Close each window or press Esc to continue. Run `python predict.py --help` for all options.

`predict.py` calls `src/pipeline.py`, which uses `src/detector.py` to detect and crop boxes and `src/assessor.py` to score them. Model paths are defined in `src/paths.py`. The Python interface supports `predict(..., return_heatmaps=True)`.

## Sources

The detector uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) trained on [SCD](https://github.com/yancie-yjr/scd.github.io). The code in `src/adaptcliplib/` is adapted from [AdaptCLIP](https://github.com/gaobb/AdaptCLIP) ([license](src/adaptcliplib/LICENSE)) and includes components from [OpenAI CLIP](https://github.com/openai/CLIP).
