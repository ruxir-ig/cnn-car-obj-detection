from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

matplotlib.use("Agg")


def save_history_csv(history: dict[str, list[float]], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    metric_names = list(history.keys())
    epoch_count = len(next(iter(history.values()))) if history else 0

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", *metric_names])
        for epoch_index in range(epoch_count):
            row = [epoch_index + 1]
            for metric_name in metric_names:
                values = history.get(metric_name, [])
                row.append(values[epoch_index] if epoch_index < len(values) else "")
            writer.writerow(row)


def save_comparison_csv(results: list[dict[str, float | int | str]], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not results:
        return

    fieldnames = sorted({key for row in results for key in row})
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def save_json(payload: dict | list, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def plot_training_histories(
    histories: dict[str, dict[str, list[float]]],
    output_dir: str | Path,
) -> None:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    metric_specs = (
        ("loss", "Training Loss", "Loss"),
        ("val_loss", "Validation Loss", "Loss"),
        ("bbox_output_bbox_iou", "Training Bounding Box IoU", "IoU"),
        ("val_bbox_output_bbox_iou", "Validation Bounding Box IoU", "IoU"),
        ("bbox_output_detection_accuracy", "Training Detection Accuracy", "Accuracy"),
        ("val_bbox_output_detection_accuracy", "Validation Detection Accuracy", "Accuracy"),
    )

    for metric_key, title, y_label in metric_specs:
        available = {
            optimizer_name: history[metric_key]
            for optimizer_name, history in histories.items()
            if metric_key in history
        }
        if not available:
            continue

        plt.figure(figsize=(8, 5))
        for optimizer_name, values in available.items():
            plt.plot(
                range(1, len(values) + 1),
                values,
                marker="o",
                linewidth=2,
                label=optimizer_name.upper(),
            )
        plt.xlabel("Epoch")
        plt.ylabel(y_label)
        plt.title(title)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_root / f"{metric_key}.png", dpi=180)
        plt.close()


def plot_optimizer_bars(
    results: list[dict[str, float | int | str]],
    metric_key: str,
    title: str,
    output_path: str | Path,
) -> None:
    rows = [row for row in results if metric_key in row]
    if not rows:
        return

    plt.figure(figsize=(8, 5))
    optimizer_names = [str(row["optimizer"]).upper() for row in rows]
    metric_values = [float(row[metric_key]) for row in rows]
    bars = plt.bar(optimizer_names, metric_values, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    plt.title(title)
    plt.ylabel(metric_key)
    plt.grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, metric_values):
        plt.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom")
    plt.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=180)
    plt.close()


def save_prediction_grid(
    model,
    records,
    image_size: int,
    output_path: str | Path,
    sample_count: int = 6,
    seed: int = 42,
) -> None:
    if not records:
        return

    from tensorflow.keras.applications.resnet50 import preprocess_input

    rng = random.Random(seed)
    selected_records = list(records)
    if len(selected_records) > sample_count:
        selected_records = rng.sample(selected_records, sample_count)

    columns = 2
    rows = math.ceil(len(selected_records) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(12, rows * 5))
    axes = np.atleast_1d(axes).reshape(-1)

    for axis, record in zip(axes, selected_records):
        image = Image.open(record.image_path).convert("RGB").resize((image_size, image_size))
        image_array = np.asarray(image, dtype=np.float32)
        input_batch = np.expand_dims(preprocess_input(image_array.copy()), axis=0)
        prediction = model.predict(input_batch, verbose=0)

        predicted_box = np.clip(np.asarray(prediction["bbox_output"][0], dtype=np.float32), 0.0, 1.0)
        predicted_score = float(np.asarray(prediction["class_output"][0]).squeeze())
        true_box = np.asarray(record.bbox, dtype=np.float32)
        iou_score = _bbox_iou_numpy(true_box, predicted_box)

        axis.imshow(image)
        axis.add_patch(_rectangle_from_box(true_box, image_size, "#00a651", "ground truth"))
        axis.add_patch(_rectangle_from_box(predicted_box, image_size, "#ff7f0e", "prediction"))
        axis.set_title(
            f"{Path(record.image_path).name}\nscore={predicted_score:.3f}  IoU={iou_score:.3f}"
        )
        axis.axis("off")

    for axis in axes[len(selected_records) :]:
        axis.axis("off")

    figure.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _rectangle_from_box(box: np.ndarray, image_size: int, color: str, label: str) -> Rectangle:
    x_min, y_min, x_max, y_max = [float(value) for value in box]
    pixel_x_min = x_min * image_size
    pixel_y_min = y_min * image_size
    width = (x_max - x_min) * image_size
    height = (y_max - y_min) * image_size
    return Rectangle(
        (pixel_x_min, pixel_y_min),
        width,
        height,
        fill=False,
        edgecolor=color,
        linewidth=2.0,
        linestyle="-" if label == "ground truth" else "--",
    )


def _bbox_iou_numpy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    x_min = max(float(y_true[0]), float(y_pred[0]))
    y_min = max(float(y_true[1]), float(y_pred[1]))
    x_max = min(float(y_true[2]), float(y_pred[2]))
    y_max = min(float(y_true[3]), float(y_pred[3]))

    intersection = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)
    true_area = max(0.0, float(y_true[2]) - float(y_true[0])) * max(
        0.0, float(y_true[3]) - float(y_true[1])
    )
    pred_area = max(0.0, float(y_pred[2]) - float(y_pred[0])) * max(
        0.0, float(y_pred[3]) - float(y_pred[1])
    )
    union = true_area + pred_area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union
