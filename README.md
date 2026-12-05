# VSCD

VSCD detects cardboard boxes and classifies them as damaged or normal.

## Environment setup

Create a Python 3.11 environment and install the dependencies from the project directory.

```powershell
conda create -n vscb python=3.11
conda activate vscb
python -m pip install -r requirements.txt
```

The requirements pin the versions used in the current Windows environment, including the CUDA 13.0 PyTorch builds.

## Model weights

Obtain the checkpoints separately and place them at these paths relative to the project root.

| Route | Checkpoints |
| --- | --- |
| Single YOLO | `Weights/damage_baseline/best.pt` |
| Two-stage YOLO | `Weights/box_detection/best.pt` and `Weights/yolo_classifier/best.pt` |
| YOLO + CLIP | `Weights/box_detection/best.pt` and the selected CLIP checkpoint (`Weights/adaptclip/epoch_15.pth`, `Weights/adaclip/pretrained_all.pth`, or `Weights/anomalyclip/epoch_15.pth`) |

All CLIP variants also require `ViT-L-14-336px.pt`. If the file is already on your machine, create or edit `.env` in the project root and set `CLIP_BACKBONE_PATH` to its location. Write the path without quotes, including when it contains spaces.

```dotenv
CLIP_BACKBONE_PATH=D:/models/ViT-L-14-336px.pt
```

Relative paths are resolved from the project root. If `.env` is missing or `CLIP_BACKBONE_PATH` is empty, the loader uses `%USERPROFILE%\.cache\clip\ViT-L-14-336px.pt` on Windows. Each machine can keep its own `.env`.

## Image prediction

```powershell
python script/predict.py "D:\images\box.jpg" --route single_yolo
python script/predict.py "D:\images\box.jpg" --route two_yolo
python script/predict.py "D:\images\box.jpg" --route clip --clip-model adaptclip --threshold 0.7459690272808075
```

The routes are single YOLO, two-stage YOLO, and YOLO with CLIP. CLIP models include `adaptclip`, `adaclip`, and `anomalyclip`. Supply a suitable `--threshold` for the chosen model. The AdaptCLIP threshold above was selected on this project's validation set.

Pass one or more image paths. Each annotated image opens in a window; close it or press Esc to view the next image. Add `--device cuda:0` to select a GPU, or `--device cpu` for CPU inference.

## Evaluation

Prepare a YOLO-format detection dataset separately with class `0: Damaged` and class `1: Normal`. Set `--dataset` to its YAML file.

```powershell
$dataset = "D:\datasets\box_damage\data.yaml"
python script/evaluate.py --dataset $dataset --split test --route single_yolo
python script/evaluate.py --dataset $dataset --split test --route two_yolo
python script/evaluate.py --dataset $dataset --split test --route clip --clip-model adaptclip --threshold 0.7459690272808075
```

The script evaluates the full selected `train`, `val`, or `test` split. It prints overall and per-class metrics and saves a JSON summary in `result/`.

## Documentation

| Document | Description |
| --- | --- |
| [Project structure](doc/PROJECT_STRUCTURE.md) | Purpose of each project folder. |
| [External references](doc/REFERENCES.md) | Models, datasets, and third-party code. |

Run `python script/predict.py --help` or `python script/evaluate.py --help` for all command options.
