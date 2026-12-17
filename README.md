# VSCD

YOLO detects cardboard boxes. AdaptCLIP scores each RGB crop. Scores above the threshold indicate damage. The default threshold (0.7459690272808075) was selected on the project validation set.

## Setup

Use Python 3.11. The pinned PyTorch wheels target CUDA 13.0. For GPU inference use a compatible NVIDIA driver. The server selects CPU if CUDA is unavailable.

```powershell
conda create -n vscb python=3.11 -y
conda activate vscb
python -m pip install -r requirements.txt
python -m pip check
```

The repository includes the YOLO detector and AdaptCLIP adapters. Run the following command once before starting the API to download the CLIP backbone from [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/clip.py).

```powershell
python script/download_clip.py
```

The script uses the Python 3.11 standard library. It checks SHA-256 before installing the download and skips an existing valid file. Allow about 934 MB for the download.

| Model | Project-relative path | Source |
| --- | --- | --- |
| YOLO box detector | `weights/box_detection/best.pt` | Included |
| AdaptCLIP adapters | `weights/adaptclip/epoch_15.pth` | Included |
| CLIP ViT-L/14 at 336px | `weights/clip/ViT-L-14-336px.pt` | Download script |

## Local API

Run `python app.py` in the vscb environment. The server loads and warms up both models once. Use one worker per GPU. Wait for startup to complete, then open http://127.0.0.1:8000/docs or use a second PowerShell window.

```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe -F "image=@D:\images\box.jpg" http://127.0.0.1:8000/predict -o result.json
```

POST /predict accepts one multipart image up to 16 MiB. Optional form fields include `conf` (default 0.25), `threshold` (default 0.7459690272808075), `return_heatmap` and `return_visualization` (both default true). Disable both to get numbers only. Inference is serialized. Stop the process with Ctrl+C to release GPU memory.

The response includes image dimensions, counts, detections, stage timings in milliseconds and Base64 images. Each detection includes pixel bounds [left, top, right, bottom) with exclusive right and bottom, YOLO confidence and AdaptCLIP anomaly score. The label is Damaged (0) above the threshold and Normal (1) otherwise. The detection JPEG shows YOLO confidence. The heatmap PNG uses the maximum anomaly value where boxes overlap and a fixed 0-1 color scale. The overlay JPEG requires both image options.

Check that `/health` returns `status` set to `ready` and the expected device. Submit a photo containing a box to `/predict` to verify the full pipeline.

## Sources

The detector uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) trained on [SCD](https://github.com/yancie-yjr/scd.github.io). The code in `src/adaptcliplib/` is adapted from [AdaptCLIP](https://github.com/gaobb/AdaptCLIP) ([license](src/adaptcliplib/LICENSE)) and includes components from [OpenAI CLIP](https://github.com/openai/CLIP).
