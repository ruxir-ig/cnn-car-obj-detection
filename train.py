from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from car_detection.data import (  # noqa: E402
    build_tf_dataset,
    discover_dataset,
    split_records,
    summarize_records,
)
from car_detection.model import DEFAULT_LEARNING_RATES, build_detector, compile_detector  # noqa: E402
from car_detection.reporting import (  # noqa: E402
    plot_optimizer_bars,
    plot_training_histories,
    save_comparison_csv,
    save_history_csv,
    save_json,
    save_prediction_grid,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a ResNet50-based car detector.")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Path to extracted dataset.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-split", type=float, default=0.7)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument(
        "--optimizers",
        nargs="+",
        default=["adam", "rmsprop", "sgd"],
        help="Optimizers to compare.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tf = _import_tensorflow()
    _set_seed(args.seed, tf)

    artifacts_dir = args.artifacts_dir.resolve()
    models_dir = artifacts_dir / "models"
    histories_dir = artifacts_dir / "histories"
    reports_dir = artifacts_dir / "reports"
    plots_dir = artifacts_dir / "plots"
    visuals_dir = artifacts_dir / "visualizations"
    for directory in (models_dir, histories_dir, reports_dir, plots_dir, visuals_dir):
        directory.mkdir(parents=True, exist_ok=True)

    dataset = discover_dataset(args.dataset_root)
    train_records, val_records, test_records = split_records(
        dataset.records,
        train_split=args.train_split,
        val_split=args.val_split,
        seed=args.seed,
    )

    dataset_summary = {
        "dataset_root": str(args.dataset_root.resolve()),
        "annotation_format": dataset.annotation_format,
        "train_split": args.train_split,
        "val_split": args.val_split,
        "test_split": 1.0 - args.train_split - args.val_split,
        "full_dataset": summarize_records(dataset.records),
        "train": summarize_records(train_records),
        "validation": summarize_records(val_records),
        "test": summarize_records(test_records),
    }
    save_json(dataset_summary, reports_dir / "dataset_summary.json")

    train_dataset = build_tf_dataset(
        train_records,
        image_size=args.image_size,
        batch_size=args.batch_size,
        training=True,
        seed=args.seed,
    )
    val_dataset = build_tf_dataset(
        val_records,
        image_size=args.image_size,
        batch_size=args.batch_size,
        training=False,
        seed=args.seed,
    )
    test_dataset = build_tf_dataset(
        test_records,
        image_size=args.image_size,
        batch_size=args.batch_size,
        training=False,
        seed=args.seed,
    )

    histories: dict[str, dict[str, list[float]]] = {}
    comparison_rows: list[dict[str, float | int | str]] = []

    for optimizer_name in args.optimizers:
        optimizer_key = optimizer_name.lower()
        if optimizer_key not in DEFAULT_LEARNING_RATES:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

        print(f"\nTraining with {optimizer_key.upper()}...")
        tf.keras.backend.clear_session()
        _set_seed(args.seed, tf)

        model = build_detector(image_size=args.image_size)
        compile_detector(model, optimizer_key, DEFAULT_LEARNING_RATES[optimizer_key])

        checkpoint_path = models_dir / f"{optimizer_key}_best.keras"
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=args.epochs,
            callbacks=_build_callbacks(tf, checkpoint_path),
            verbose=1,
        )

        histories[optimizer_key] = {
            metric_name: [float(value) for value in values]
            for metric_name, values in history.history.items()
        }
        save_history_csv(histories[optimizer_key], histories_dir / f"{optimizer_key}.csv")

        evaluation = model.evaluate(test_dataset, return_dict=True, verbose=0)
        visual_output = visuals_dir / f"{optimizer_key}_predictions.png"
        save_prediction_grid(
            model=model,
            records=test_records,
            image_size=args.image_size,
            output_path=visual_output,
            seed=args.seed,
        )

        best_epoch = _best_epoch(histories[optimizer_key])
        row = {
            "optimizer": optimizer_key,
            "learning_rate": DEFAULT_LEARNING_RATES[optimizer_key],
            "best_epoch": best_epoch,
        }
        row.update({f"test_{key}": float(value) for key, value in evaluation.items()})

        for metric_name, values in histories[optimizer_key].items():
            if values:
                row[f"last_{metric_name}"] = float(values[-1])

        comparison_rows.append(row)

    save_comparison_csv(comparison_rows, reports_dir / "optimizer_comparison.csv")
    save_json(comparison_rows, reports_dir / "optimizer_comparison.json")

    best_row = _select_best_run(comparison_rows)
    save_json(best_row, reports_dir / "best_optimizer.json")
    plot_training_histories(histories, plots_dir)
    plot_optimizer_bars(
        comparison_rows,
        metric_key="test_bbox_output_bbox_iou",
        title="Test Bounding Box IoU by Optimizer",
        output_path=plots_dir / "test_bbox_output_bbox_iou.png",
    )
    plot_optimizer_bars(
        comparison_rows,
        metric_key="test_bbox_output_detection_accuracy",
        title="Test Detection Accuracy by Optimizer",
        output_path=plots_dir / "test_bbox_output_detection_accuracy.png",
    )

    print("\nTraining complete.")
    print(json.dumps(best_row, indent=2))


def _import_tensorflow():
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "TensorFlow is not installed in this environment. Sync the project with `uv sync` "
            "or install the dependencies from `requirements.txt` in a supported Python "
            "environment first."
        ) from exc
    return tf


def _set_seed(seed: int, tf) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _build_callbacks(tf, checkpoint_path: Path):
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_bbox_output_detection_accuracy",
            mode="max",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_bbox_output_detection_accuracy",
            mode="max",
            save_best_only=True,
        ),
    ]


def _best_epoch(history: dict[str, list[float]]) -> int:
    if "val_bbox_output_detection_accuracy" in history and history["val_bbox_output_detection_accuracy"]:
        values = history["val_bbox_output_detection_accuracy"]
        return int(np.argmax(values)) + 1
    if "val_loss" in history and history["val_loss"]:
        values = history["val_loss"]
        return int(np.argmin(values)) + 1
    return 0


def _select_best_run(rows: list[dict[str, float | int | str]]) -> dict[str, float | int | str]:
    def sort_key(row: dict[str, float | int | str]):
        detection_accuracy = float(row.get("test_bbox_output_detection_accuracy", 0.0))
        bbox_iou = float(row.get("test_bbox_output_bbox_iou", 0.0))
        test_loss = float(row.get("test_loss", float("inf")))
        return (detection_accuracy, bbox_iou, -test_loss)

    return max(rows, key=sort_key)


if __name__ == "__main__":
    main()
