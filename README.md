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
├── .python-version
├── pyproject.toml
├── src/car_detection/
│   ├── data.py
│   ├── model.py
│   └── reporting.py
├── train.py
├── requirements.txt
└── README.md
```

## Environment

This repo is `uv` compatible and expects Python `3.12`. The workspace itself is currently on Python `3.14.4`, which is not the environment you should use for training.

Recommended:

```bash
uv sync
```

If you do not already have Python `3.12` available locally, `uv` can install it:

```bash
uv python install 3.12
uv sync
```

You can then run commands either through `uv run ...` or by activating `.venv`.

## Step-by-Step Run

1. Clone the repository and enter it.

```bash
git clone git@github.com:ruxir-ig/cnn-car-obj-detection.git
cd cnn-car-obj-detection
```

2. Install Python `3.12` and sync the environment with `uv`.

```bash
uv python install 3.12
uv sync
```

3. Install the Kaggle CLI if you do not already have it.

```bash
uv tool install kaggle
```

4. Create a Kaggle API token.

- Open `https://www.kaggle.com/settings`
- In the `API` section, click `Create New Token`
- This downloads a file named `kaggle.json`

5. Configure the Kaggle token locally.

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

6. Download the dataset into this repo.

```bash
mkdir -p data/raw
kaggle datasets download -d sshikamaru/car-object-detection -p data/raw
unzip data/raw/car-object-detection.zip -d data/raw
```

7. Verify that images and annotations are present.

```bash
find data/raw -maxdepth 3 | sed -n '1,40p'
```

8. Start training.

```bash
uv run train.py \
  --dataset-root data/raw \
  --epochs 20 \
  --batch-size 32 \
  --image-size 224 \
  --optimizers adam rmsprop sgd
```

9. Check the generated artifacts.

- `artifacts/models/`
- `artifacts/histories/`
- `artifacts/plots/`
- `artifacts/reports/optimizer_comparison.csv`
- `artifacts/reports/best_optimizer.json`
- `artifacts/visualizations/`

## `uv` workflow

Install dependencies:

```bash
uv sync
```

Run training:

```bash
uv run train.py \
  --dataset-root data/raw \
  --epochs 20 \
  --batch-size 32 \
  --image-size 224 \
  --optimizers adam rmsprop sgd
```

Open a shell inside the managed environment:

```bash
source .venv/bin/activate
```

If you still want a plain `pip` workflow, `requirements.txt` is kept for compatibility, but `pyproject.toml` is now the primary dependency source for this project.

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
uv run train.py \
  --dataset-root data/raw \
  --epochs 20 \
  --batch-size 32 \
  --image-size 224 \
  --optimizers adam rmsprop sgd
```

## Example Run Result

From the recorded run in this repository, the script selected `RMSprop` as the best optimizer under its current ranking logic.

Reported test metrics from that run:

- test classification accuracy: `0.7222` or about `72.22%`
- test bounding-box IoU: `0.0000`
- test detection accuracy at IoU `>= 0.50`: `0.0000`
- test loss: `1.0538`

Last logged training and validation metrics for the selected `RMSprop` run:

- training classification accuracy: `1.0000`
- validation classification accuracy: `1.0000`
- training bounding-box IoU: `0.0418`
- validation bounding-box IoU: `0.0033`

Interpretation:

- The classification head learned to separate samples well on this split.
- The localization head did not learn useful bounding boxes yet.
- So the current project achieved moderate classification accuracy, but poor object-detection accuracy on the reported test split.

This is important because for an object detection project, `IoU` and detection accuracy matter more than classification accuracy alone.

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
- CPU-only TensorFlow startup logs are normal if CUDA is not installed. The messages about missing GPU libraries do not stop CPU training.
- On the first run, Keras may download pretrained `ResNet50` weights automatically before training starts.
