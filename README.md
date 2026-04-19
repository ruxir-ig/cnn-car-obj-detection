# Car Object Detection with ResNet50

TensorFlow/Keras project for car object detection using a ResNet50 backbone and optimizer-wise comparison across `Adam`, `RMSprop`, and `SGD`.

The dataset target for this repo is Kaggle's **Car Object Detection** dataset:

- Dataset: https://www.kaggle.com/datasets/sshikamaru/car-object-detection

## What this project does

- Uses transfer learning with `ResNet50` from Keras applications.
- Builds a compact detector with two heads:
  - `class_output`: predicts whether a car annotation is present.
  - `bbox_output`: predicts a normalized bounding box `[xmin, ymin, xmax, ymax]`.
- Trains the same architecture with multiple optimizers and saves:
  - model checkpoints
  - per-epoch histories
  - optimizer comparison CSV/JSON reports
  - plots for loss, IoU, and detection accuracy
  - qualitative prediction grids

## Annotation support

The Kaggle dataset card is public, but the exact annotation layout is not obvious from the card alone. To keep the repo usable, the loader auto-detects these common formats:

- CSV annotations with image path/name and bounding-box columns
- YOLO text files
- Pascal VOC XML
- COCO JSON

If an image has multiple car boxes, the training pipeline keeps the **largest** box as the primary target. That keeps the project aligned with a lightweight ResNet50 detector for academic comparison work.

## Project structure

```text
.
├── src/car_detection/
│   ├── data.py
│   ├── model.py
│   └── reporting.py
├── train.py
├── requirements.txt
└── README.md
```

## Environment

This workspace currently uses Python `3.14.4`, but TensorFlow is not installed here. Use a dedicated virtual environment with a TensorFlow-supported Python version before training.

Recommended:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset setup

Download the Kaggle dataset and extract it under `data/raw/`.

Example layout:

```text
data/raw/
├── annotations.csv
├── images/
│   ├── 000001.jpg
│   ├── 000002.jpg
│   └── ...
```

If the dataset instead contains `*.xml`, `*.txt`, or `*.json` annotations, place the extracted folder under `data/raw/` unchanged. The loader scans recursively.

## Train and compare optimizers

```bash
python train.py \
  --dataset-root data/raw \
  --epochs 20 \
  --batch-size 32 \
  --image-size 224 \
  --optimizers adam rmsprop sgd
```

## Outputs

Training artifacts are written to `artifacts/`:

- `artifacts/models/`: best checkpoint for each optimizer
- `artifacts/histories/`: per-epoch logs as CSV
- `artifacts/plots/`: comparison plots
- `artifacts/reports/optimizer_comparison.csv`
- `artifacts/reports/optimizer_comparison.json`
- `artifacts/reports/dataset_summary.json`
- `artifacts/reports/best_optimizer.json`
- `artifacts/visualizations/`: prediction grids

## Metrics used

- classification accuracy
- bounding-box IoU
- detection accuracy at IoU >= `0.50`

For this mini-project, the most useful comparison signals are usually:

- `bbox_output_bbox_iou`
- `bbox_output_detection_accuracy`
- `val_loss`

## Notes

- The model uses ImageNet initialization by default.
- If TensorFlow cannot download pretrained weights in your environment, update `build_detector(..., weights=None)` in `src/car_detection/model.py`.
- For small datasets, early stopping is enabled to reduce overfitting.
