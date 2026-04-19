from __future__ import annotations

import csv
import json
import random
import xml.etree.ElementTree as element_tree
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CAR_LABEL_ALIASES = {"car", "cars", "vehicle", "vehicles", "automobile", "auto"}


@dataclass(frozen=True)
class DetectionRecord:
    image_path: str
    bbox: tuple[float, float, float, float]
    label: int


@dataclass(frozen=True)
class DatasetBundle:
    records: list[DetectionRecord]
    annotation_format: str


def discover_dataset(dataset_root: str | Path) -> DatasetBundle:
    root = Path(dataset_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    images = _discover_images(root)
    if not images:
        raise FileNotFoundError(f"No images found under dataset root: {root}")

    parsers = (
        ("csv", _parse_csv_annotations),
        ("coco_json", _parse_coco_annotations),
        ("pascal_voc_xml", _parse_pascal_voc_annotations),
        ("yolo_txt", _parse_yolo_annotations),
    )

    for name, parser in parsers:
        records = parser(root, images)
        if records:
            return DatasetBundle(records=records, annotation_format=name)

    raise RuntimeError(
        "No supported annotations found. Supported formats: CSV, COCO JSON, "
        "Pascal VOC XML, YOLO TXT."
    )


def split_records(
    records: list[DetectionRecord],
    train_split: float = 0.7,
    val_split: float = 0.15,
    seed: int = 42,
) -> tuple[list[DetectionRecord], list[DetectionRecord], list[DetectionRecord]]:
    if not 0 < train_split < 1:
        raise ValueError("train_split must be between 0 and 1.")
    if not 0 <= val_split < 1:
        raise ValueError("val_split must be between 0 and 1.")
    if train_split + val_split >= 1:
        raise ValueError("train_split + val_split must be < 1.")
    if len(records) < 3:
        raise ValueError("At least 3 annotated samples are required to split the dataset.")

    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_size = max(1, int(round(total * train_split)))
    val_size = max(1, int(round(total * val_split)))

    if train_size + val_size >= total:
        train_size = max(1, total - 2)
        val_size = 1

    train_end = train_size
    val_end = train_end + val_size

    train_records = shuffled[:train_end]
    val_records = shuffled[train_end:val_end]
    test_records = shuffled[val_end:]

    if not val_records or not test_records:
        raise ValueError("Dataset split produced an empty validation or test partition.")

    return train_records, val_records, test_records


def build_tf_dataset(
    records: list[DetectionRecord],
    image_size: int,
    batch_size: int,
    training: bool,
    seed: int,
):
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.resnet50 import preprocess_input
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorFlow is required to build datasets. Install dependencies first."
        ) from exc

    image_paths = np.array([record.image_path for record in records])
    boxes = np.array([record.bbox for record in records], dtype=np.float32)
    labels = np.array([record.label for record in records], dtype=np.float32)

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, boxes, labels))

    if training:
        dataset = dataset.shuffle(
            buffer_size=max(len(records), batch_size * 8),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def _prepare_example(path, box, label):
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (image_size, image_size))
        image = tf.cast(image, tf.float32)

        if training:
            flip = tf.random.uniform((), seed=seed) > 0.5
            image = tf.cond(flip, lambda: tf.image.flip_left_right(image), lambda: image)
            box = tf.cond(
                flip,
                lambda: tf.stack([1.0 - box[2], box[1], 1.0 - box[0], box[3]]),
                lambda: box,
            )
            image = tf.image.random_brightness(image, max_delta=0.08)
            image = tf.image.random_contrast(image, lower=0.9, upper=1.1)

        image = preprocess_input(image)
        targets = {
            "class_output": tf.expand_dims(label, axis=-1),
            "bbox_output": box,
        }
        return image, targets

    dataset = dataset.map(_prepare_example, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def summarize_records(records: list[DetectionRecord]) -> dict[str, float | int]:
    positive_records = [record for record in records if record.label == 1]
    areas = [
        (record.bbox[2] - record.bbox[0]) * (record.bbox[3] - record.bbox[1])
        for record in positive_records
    ]
    return {
        "samples": len(records),
        "positive_samples": len(positive_records),
        "negative_samples": len(records) - len(positive_records),
        "mean_bbox_area": float(np.mean(areas)) if areas else 0.0,
        "max_bbox_area": float(np.max(areas)) if areas else 0.0,
        "min_bbox_area": float(np.min(areas)) if areas else 0.0,
    }


def _discover_images(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _parse_csv_annotations(root: Path, images: list[Path]) -> list[DetectionRecord]:
    image_index = _build_image_index(images)
    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        return []

    for csv_file in csv_files:
        with csv_file.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                continue

            columns = {field.lower().strip(): field for field in reader.fieldnames if field}
            image_column = _select_column(
                columns,
                ("filename", "file_name", "image", "image_name", "image_path", "path", "filepath"),
            )
            xmin_column = _select_column(columns, ("xmin", "x_min", "x1", "left"))
            ymin_column = _select_column(columns, ("ymin", "y_min", "y1", "top"))
            xmax_column = _select_column(columns, ("xmax", "x_max", "x2", "right"))
            ymax_column = _select_column(columns, ("ymax", "y_max", "y2", "bottom"))
            if not all((image_column, xmin_column, ymin_column, xmax_column, ymax_column)):
                continue

            width_column = _select_column(columns, ("width", "image_width", "img_width", "w"))
            height_column = _select_column(columns, ("height", "image_height", "img_height", "h"))
            class_column = _select_column(columns, ("class", "label", "category", "name"))
            grouped_boxes: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)

            for row in reader:
                image_path = _resolve_image_path(row[image_column], root, image_index)
                if image_path is None:
                    continue
                if class_column and not _is_car_label(row.get(class_column)):
                    continue

                width = _to_optional_float(row.get(width_column)) if width_column else None
                height = _to_optional_float(row.get(height_column)) if height_column else None
                if width is None or height is None:
                    width, height = _image_size(image_path)

                bbox = _normalize_bbox(
                    (
                        row.get(xmin_column),
                        row.get(ymin_column),
                        row.get(xmax_column),
                        row.get(ymax_column),
                    ),
                    width,
                    height,
                )
                if bbox is not None:
                    grouped_boxes[str(image_path)].append(bbox)

            records = _grouped_boxes_to_records(grouped_boxes)
            if records:
                return records

    return []


def _parse_coco_annotations(root: Path, images: list[Path]) -> list[DetectionRecord]:
    image_index = _build_image_index(images)
    json_files = sorted(root.rglob("*.json"))
    if not json_files:
        return []

    for json_file in json_files:
        try:
            payload = json.loads(json_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue

        if not isinstance(payload, dict):
            continue
        if not {"images", "annotations"} <= payload.keys():
            continue

        category_lookup = {
            item["id"]: str(item.get("name", ""))
            for item in payload.get("categories", [])
            if isinstance(item, dict) and "id" in item
        }
        image_lookup = {
            item["id"]: _resolve_image_path(item.get("file_name", ""), root, image_index)
            for item in payload.get("images", [])
            if isinstance(item, dict) and "id" in item
        }
        grouped_boxes: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)

        for item in payload.get("annotations", []):
            if not isinstance(item, dict):
                continue
            image_path = image_lookup.get(item.get("image_id"))
            if image_path is None:
                continue
            category_name = category_lookup.get(item.get("category_id"))
            if category_name and not _is_car_label(category_name):
                continue
            coco_box = item.get("bbox")
            if not coco_box or len(coco_box) != 4:
                continue

            width, height = _image_size(image_path)
            x_min, y_min, box_width, box_height = [float(value) for value in coco_box]
            bbox = _normalize_bbox(
                (x_min, y_min, x_min + box_width, y_min + box_height),
                width,
                height,
            )
            if bbox is not None:
                grouped_boxes[str(image_path)].append(bbox)

        records = _grouped_boxes_to_records(grouped_boxes)
        if records:
            return records

    return []


def _parse_pascal_voc_annotations(root: Path, images: list[Path]) -> list[DetectionRecord]:
    xml_files = sorted(root.rglob("*.xml"))
    if not xml_files:
        return []

    image_index = _build_image_index(images)
    grouped_boxes: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)

    for xml_file in xml_files:
        try:
            tree = element_tree.parse(xml_file)
        except element_tree.ParseError:
            continue

        root_node = tree.getroot()
        filename_node = root_node.findtext("filename", default="")
        image_path = _resolve_image_path(filename_node, root, image_index)
        if image_path is None:
            image_path = _resolve_image_path(xml_file.stem, root, image_index)
        if image_path is None:
            continue

        width_node = root_node.findtext("./size/width")
        height_node = root_node.findtext("./size/height")
        width = _to_optional_float(width_node)
        height = _to_optional_float(height_node)
        if width is None or height is None:
            width, height = _image_size(image_path)

        for object_node in root_node.findall("object"):
            label = object_node.findtext("name", default="")
            if label and not _is_car_label(label):
                continue
            bbox_node = object_node.find("bndbox")
            if bbox_node is None:
                continue

            bbox = _normalize_bbox(
                (
                    bbox_node.findtext("xmin"),
                    bbox_node.findtext("ymin"),
                    bbox_node.findtext("xmax"),
                    bbox_node.findtext("ymax"),
                ),
                width,
                height,
            )
            if bbox is not None:
                grouped_boxes[str(image_path)].append(bbox)

    return _grouped_boxes_to_records(grouped_boxes)


def _parse_yolo_annotations(root: Path, images: list[Path]) -> list[DetectionRecord]:
    label_files = sorted(root.rglob("*.txt"))
    label_lookup = defaultdict(list)
    for label_file in label_files:
        label_lookup[label_file.stem].append(label_file)

    grouped_boxes: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    found_any = False

    for image_path in images:
        candidates = label_lookup.get(image_path.stem, [])
        if not candidates:
            continue

        width, height = _image_size(image_path)
        found_any = True
        for label_file in candidates:
            for line in label_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_name_or_id = parts[0]
                if class_name_or_id.isalpha() and not _is_car_label(class_name_or_id):
                    continue

                _, x_center, y_center, box_width, box_height = parts
                x_center = float(x_center)
                y_center = float(y_center)
                box_width = float(box_width)
                box_height = float(box_height)
                bbox = _normalize_bbox(
                    (
                        x_center - box_width / 2,
                        y_center - box_height / 2,
                        x_center + box_width / 2,
                        y_center + box_height / 2,
                    ),
                    width,
                    height,
                )
                if bbox is not None:
                    grouped_boxes[str(image_path)].append(bbox)

    if not found_any:
        return []
    return _grouped_boxes_to_records(grouped_boxes)


def _grouped_boxes_to_records(
    grouped_boxes: dict[str, list[tuple[float, float, float, float]]]
) -> list[DetectionRecord]:
    records: list[DetectionRecord] = []
    for image_path, boxes in grouped_boxes.items():
        primary_box = _select_primary_box(boxes)
        if primary_box is None:
            continue
        records.append(DetectionRecord(image_path=image_path, bbox=primary_box, label=1))
    return sorted(records, key=lambda record: record.image_path)


def _build_image_index(images: Iterable[Path]) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for image_path in images:
        normalized_path = image_path.as_posix()
        index[normalized_path] = image_path
        index[image_path.name] = image_path
        index[image_path.stem] = image_path
        index[image_path.relative_to(image_path.anchor).as_posix()] = image_path
    return index


def _resolve_image_path(raw_value: str | None, root: Path, image_index: dict[str, Path]) -> Path | None:
    if not raw_value:
        return None

    normalized = str(raw_value).strip().replace("\\", "/")
    candidates = [
        normalized,
        Path(normalized).name,
        Path(normalized).stem,
    ]

    for candidate in candidates:
        if candidate in image_index:
            return image_index[candidate]

    direct_path = (root / normalized).resolve()
    if direct_path.exists() and direct_path.is_file():
        return direct_path

    return None


def _select_column(columns: dict[str, str], candidates: Iterable[str]) -> str | None:
    for candidate in candidates:
        if candidate in columns:
            return columns[candidate]
    return None


def _is_car_label(raw_value: str | None) -> bool:
    if raw_value is None:
        return True
    value = str(raw_value).strip().lower()
    if not value:
        return True
    return value in CAR_LABEL_ALIASES or value == "0"


def _normalize_bbox(
    values: tuple[str | float | None, str | float | None, str | float | None, str | float | None],
    width: float,
    height: float,
) -> tuple[float, float, float, float] | None:
    x_min, y_min, x_max, y_max = (_to_optional_float(value) for value in values)
    if None in {x_min, y_min, x_max, y_max}:
        return None

    x_min = float(x_min)
    y_min = float(y_min)
    x_max = float(x_max)
    y_max = float(y_max)

    if max(abs(x_min), abs(y_min), abs(x_max), abs(y_max)) > 1.0:
        x_min /= width
        x_max /= width
        y_min /= height
        y_max /= height

    x_min, x_max = sorted((float(np.clip(x_min, 0.0, 1.0)), float(np.clip(x_max, 0.0, 1.0))))
    y_min, y_max = sorted((float(np.clip(y_min, 0.0, 1.0)), float(np.clip(y_max, 0.0, 1.0))))

    if (x_max - x_min) <= 1e-4 or (y_max - y_min) <= 1e-4:
        return None

    return (x_min, y_min, x_max, y_max)


def _select_primary_box(
    boxes: list[tuple[float, float, float, float]]
) -> tuple[float, float, float, float] | None:
    if not boxes:
        return None
    return max(boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))


def _to_optional_float(value: str | float | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


@lru_cache(maxsize=4096)
def _image_size(image_path: Path) -> tuple[float, float]:
    with Image.open(image_path) as image:
        return float(image.width), float(image.height)
