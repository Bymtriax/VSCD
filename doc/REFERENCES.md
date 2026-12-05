# References

External models, code, and datasets used by this project are listed below.

## Models and code

| Component | Use in this project | Source | License included here |
| --- | --- | --- | --- |
| AdaptCLIP | The AdaptCLIP damage assessment implementation is adapted under `src/damage_assessor/clip/adaptcliplib/`. | [AdaptCLIP](https://github.com/gaobb/AdaptCLIP) | [GPL version 2](../src/damage_assessor/clip/ADAPTCLIP_LICENSE) |
| AdaCLIP | The model implementation and configuration files under `src/damage_assessor/clip/adaclip/` are adapted from AdaCLIP. | [AdaCLIP](https://github.com/caoyunkang/AdaCLIP) | [MIT](../src/damage_assessor/clip/adaclip/LICENSE) |
| AnomalyCLIP | `AnomalyCLIP_lib/` and `prompt_ensemble.py` under `src/damage_assessor/clip/anomalyclip/` are adapted from AnomalyCLIP. | [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) | [MIT](../src/damage_assessor/clip/anomalyclip/LICENSE) |

These implementations also contain CLIP model and tokenizer components inherited through their upstream projects. See [OpenAI CLIP](https://github.com/openai/CLIP) and the upstream projects for their original sources and acknowledgements.

## Datasets

Datasets are prepared separately and are not included in this project.

| Dataset | Use | Source |
| --- | --- | --- |
| SCD (A Stacked Carton Dataset) | Used to train the first-stage box detector. Its box annotations do not provide damage labels. | [SCD project](https://github.com/yancie-yjr/scd.github.io), [paper](https://www.mdpi.com/1424-8220/22/10/3617) |
| Final Project v1 | A grouped version is one source of the merged box damage detection dataset. | [Roboflow](https://universe.roboflow.com/bdata-497-advanced-topics-in-data-visualization/final-project-zseyl) |
| Package Detection v2 | The other source of the merged box damage detection dataset. | [Roboflow](https://universe.roboflow.com/nani-tmzf6/package-detection-5ozpr/dataset/2) |
| Damaged Box Detection v1 | Image-level damaged/normal classification data; not included in the merged detection dataset. | [Roboflow](https://universe.roboflow.com/project-33xgh/damaged-box-detection) |

The merged detection dataset uses YOLO annotations with `0: Damaged` and `1: Normal`. The project's standard test split contains 512 images after manual exclusions, with 392 damaged and 121 normal annotated boxes. It is derived from the two sources above and must be prepared separately. Check each source's access and usage terms before use.

## External libraries

- [Ultralytics](https://github.com/ultralytics/ultralytics): YOLO detection and classification, prediction postprocessing, and evaluation utilities.
- [PyTorch](https://github.com/pytorch/pytorch): model execution and tensor operations.
- [OpenCV](https://github.com/opencv/opencv): image handling and display.

The project-specific pipeline, command-line scripts, and integration code connect these components. Python dependencies and pinned versions are listed in [requirements.txt](../requirements.txt).
