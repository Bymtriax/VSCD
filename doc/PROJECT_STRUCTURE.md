# Project Structure

| Folder | Purpose |
| --- | --- |
| `script/` | Command-line entry points for image prediction and dataset evaluation. |
| `src/` | Pipeline, evaluation, detection and damage-assessment implementation. |
| `src/Box_detection/` | Box detection and cropping. |
| `src/damage_assessor/single_yolo/` | Single YOLO route that detects and classifies boxes in one stage. |
| `src/damage_assessor/second_yolo/` | Classifier used after box detection in the two-YOLO route. |
| `src/damage_assessor/clip/` | CLIP scoring interface and model implementations. |
| `src/damage_assessor/clip/adaptcliplib/` | AdaptCLIP model implementation. |
| `src/damage_assessor/clip/adaclip/` | AdaCLIP inference implementation. |
| `src/damage_assessor/clip/anomalyclip/` | AnomalyCLIP inference implementation. |
| `Weights/` | YOLO and CLIP model weights, grouped by model. |
| `result/` | Evaluation reports saved by the evaluation script. |
| `doc/` | Local interface documentation. |

`src/pipeline.py` connects the selected models. `src/evaluation.py` loads dataset images and evaluates pipeline results against annotations.
