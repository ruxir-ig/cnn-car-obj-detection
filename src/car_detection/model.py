from __future__ import annotations

try:
    import tensorflow as tf
except ModuleNotFoundError:
    tf = None


def _require_tensorflow() -> None:
    if tf is None:
        raise ModuleNotFoundError(
            "TensorFlow is not installed. Use a supported Python environment and install "
            "the packages from requirements.txt before training."
        )


if tf is not None:

    def _bbox_iou_tensor(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), 0.0, 1.0)

        x_min = tf.maximum(y_true[..., 0], y_pred[..., 0])
        y_min = tf.maximum(y_true[..., 1], y_pred[..., 1])
        x_max = tf.minimum(y_true[..., 2], y_pred[..., 2])
        y_max = tf.minimum(y_true[..., 3], y_pred[..., 3])

        intersection = tf.maximum(0.0, x_max - x_min) * tf.maximum(0.0, y_max - y_min)
        true_area = tf.maximum(0.0, y_true[..., 2] - y_true[..., 0]) * tf.maximum(
            0.0, y_true[..., 3] - y_true[..., 1]
        )
        pred_area = tf.maximum(0.0, y_pred[..., 2] - y_pred[..., 0]) * tf.maximum(
            0.0, y_pred[..., 3] - y_pred[..., 1]
        )
        union = true_area + pred_area - intersection
        return tf.where(union > 0.0, intersection / union, tf.zeros_like(union))


    @tf.keras.utils.register_keras_serializable(package="car_detection")
    class BoundingBoxIoU(tf.keras.metrics.Metric):
        def __init__(self, name: str = "bbox_iou", **kwargs):
            super().__init__(name=name, **kwargs)
            self.total = self.add_weight(name="total", initializer="zeros")
            self.count = self.add_weight(name="count", initializer="zeros")

        def update_state(self, y_true, y_pred, sample_weight=None):
            scores = _bbox_iou_tensor(y_true, y_pred)
            if sample_weight is not None:
                scores = scores * tf.cast(sample_weight, tf.float32)
            self.total.assign_add(tf.reduce_sum(scores))
            self.count.assign_add(tf.cast(tf.size(scores), tf.float32))

        def result(self):
            return tf.math.divide_no_nan(self.total, self.count)

        def reset_state(self):
            self.total.assign(0.0)
            self.count.assign(0.0)


    @tf.keras.utils.register_keras_serializable(package="car_detection")
    class DetectionAccuracy(tf.keras.metrics.Metric):
        def __init__(
            self,
            iou_threshold: float = 0.5,
            name: str = "detection_accuracy",
            **kwargs,
        ):
            super().__init__(name=name, **kwargs)
            self.iou_threshold = iou_threshold
            self.matches = self.add_weight(name="matches", initializer="zeros")
            self.count = self.add_weight(name="count", initializer="zeros")

        def update_state(self, y_true, y_pred, sample_weight=None):
            matches = tf.cast(_bbox_iou_tensor(y_true, y_pred) >= self.iou_threshold, tf.float32)
            if sample_weight is not None:
                matches = matches * tf.cast(sample_weight, tf.float32)
            self.matches.assign_add(tf.reduce_sum(matches))
            self.count.assign_add(tf.cast(tf.size(matches), tf.float32))

        def result(self):
            return tf.math.divide_no_nan(self.matches, self.count)

        def reset_state(self):
            self.matches.assign(0.0)
            self.count.assign(0.0)

        def get_config(self):
            config = super().get_config()
            config.update({"iou_threshold": self.iou_threshold})
            return config


else:
    BoundingBoxIoU = None
    DetectionAccuracy = None


DEFAULT_LEARNING_RATES = {
    "adam": 1e-4,
    "rmsprop": 1e-4,
    "sgd": 1e-3,
}


def build_optimizer(name: str, learning_rate: float | None = None):
    _require_tensorflow()

    optimizer_name = name.lower()
    learning_rate = learning_rate or DEFAULT_LEARNING_RATES.get(optimizer_name, 1e-4)

    if optimizer_name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    if optimizer_name == "rmsprop":
        return tf.keras.optimizers.RMSprop(learning_rate=learning_rate, rho=0.9)
    if optimizer_name == "sgd":
        return tf.keras.optimizers.SGD(
            learning_rate=learning_rate,
            momentum=0.9,
            nesterov=True,
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def build_detector(
    image_size: int = 224,
    dropout_rate: float = 0.35,
    trainable_backbone_layers: int = 32,
    weights: str | None = "imagenet",
):
    _require_tensorflow()

    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    backbone = tf.keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_tensor=inputs,
    )
    backbone.trainable = True

    if trainable_backbone_layers > 0:
        for layer in backbone.layers[:-trainable_backbone_layers]:
            layer.trainable = False

    x = backbone.output
    x = tf.keras.layers.Conv2D(256, kernel_size=1, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(512, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)

    class_output = tf.keras.layers.Dense(1, activation="sigmoid", name="class_output")(x)
    bbox_output = tf.keras.layers.Dense(4, activation="sigmoid", name="bbox_output")(x)

    return tf.keras.Model(
        inputs=inputs,
        outputs={"class_output": class_output, "bbox_output": bbox_output},
        name="resnet50_car_detector",
    )


def compile_detector(model, optimizer_name: str, learning_rate: float | None = None):
    _require_tensorflow()

    model.compile(
        optimizer=build_optimizer(optimizer_name, learning_rate),
        loss={
            "class_output": tf.keras.losses.BinaryCrossentropy(label_smoothing=0.01),
            "bbox_output": tf.keras.losses.Huber(),
        },
        loss_weights={
            "class_output": 1.0,
            "bbox_output": 6.0,
        },
        metrics={
            "class_output": [
                tf.keras.metrics.BinaryAccuracy(name="classification_accuracy"),
            ],
            "bbox_output": [
                BoundingBoxIoU(name="bbox_iou"),
                DetectionAccuracy(name="detection_accuracy"),
            ],
        },
    )
    return model
