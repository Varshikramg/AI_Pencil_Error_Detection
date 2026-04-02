import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from sketch_core import binarize, load_image, resize_to_canvas


IMG_SIZE = 160


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a sketch similarity model that ignores zoom/rotation but detects real mistakes."
    )
    parser.add_argument("--dataset", required=True, help="Folder with clean reference sketches.")
    parser.add_argument("--output", default="models/sketch_siamese.keras", help="Where to save the model.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps-per-epoch", type=int, default=150)
    parser.add_argument("--val-steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def random_transform(image: np.ndarray) -> np.ndarray:
    canvas = resize_to_canvas(image)
    h, w = canvas.shape[:2]
    angle = random.uniform(-20, 20)
    scale = random.uniform(0.82, 1.18)
    tx = random.uniform(-0.08, 0.08) * w
    ty = random.uniform(-0.08, 0.08) * h
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    matrix[:, 2] += [tx, ty]
    transformed = cv2.warpAffine(
        canvas,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return transformed


def inject_defect(image: np.ndarray) -> np.ndarray:
    damaged = image.copy()
    mask = binarize(damaged)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return damaged

    h, w = mask.shape
    mode = random.choice(["erase", "extra_line", "blob"])
    if mode == "erase":
        center = random.randrange(len(xs))
        x, y = int(xs[center]), int(ys[center])
        rw = random.randint(max(12, w // 18), max(20, w // 8))
        rh = random.randint(max(12, h // 18), max(20, h // 8))
        cv2.rectangle(damaged, (max(0, x - rw), max(0, y - rh)), (min(w - 1, x + rw), min(h - 1, y + rh)), (255, 255, 255), -1)
    elif mode == "extra_line":
        p1 = (random.randint(0, w - 1), random.randint(0, h - 1))
        p2 = (random.randint(0, w - 1), random.randint(0, h - 1))
        cv2.line(damaged, p1, p2, (0, 0, 0), thickness=random.randint(2, 5))
    else:
        center = (random.randint(0, w - 1), random.randint(0, h - 1))
        cv2.circle(damaged, center, random.randint(8, 22), (0, 0, 0), -1)
    return damaged


def to_tensor(image: np.ndarray) -> np.ndarray:
    mask = binarize(image)
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).astype("float32") / 255.0
    rgb = np.stack([mask, mask, mask], axis=-1)
    return rgb


def build_encoder() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights=None,
        input_tensor=inputs,
        alpha=0.5,
    )
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    outputs = tf.keras.layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(x)
    return tf.keras.Model(inputs, outputs, name="sketch_encoder")


def build_model() -> tf.keras.Model:
    encoder = build_encoder()
    left = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    right = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    left_embedding = encoder(left)
    right_embedding = encoder(right)
    cosine = tf.keras.layers.Dot(axes=1, normalize=True)([left_embedding, right_embedding])
    output = tf.keras.layers.Dense(1, activation="sigmoid")(cosine)
    model = tf.keras.Model([left, right], output)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


class PairSequence(tf.keras.utils.Sequence):
    def __init__(self, image_paths: list[Path], steps: int, batch_size: int):
        self.image_paths = image_paths
        self.steps = steps
        self.batch_size = batch_size

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, index: int):
        left_batch = []
        right_batch = []
        labels = []
        for _ in range(self.batch_size):
            image = load_image(random.choice(self.image_paths))
            base = resize_to_canvas(image)
            left = random_transform(base)
            if random.random() < 0.5:
                right = random_transform(base)
                label = 1.0
            else:
                right = inject_defect(random_transform(base))
                label = 0.0
            left_batch.append(to_tensor(left))
            right_batch.append(to_tensor(right))
            labels.append(label)
        return (np.array(left_batch), np.array(right_batch)), np.array(labels, dtype=np.float32)


def collect_images(dataset: Path) -> list[Path]:
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    return [path for path in dataset.rglob("*") if path.suffix.lower() in suffixes]


def main() -> int:
    args = parse_args()
    dataset = Path(args.dataset)
    image_paths = collect_images(dataset)
    if len(image_paths) < 4:
        raise ValueError("The dataset folder must contain at least 4 clean sketch images.")

    random.shuffle(image_paths)
    split = max(1, int(len(image_paths) * 0.8))
    train_paths = image_paths[:split]
    val_paths = image_paths[split:] or image_paths[: max(1, len(image_paths) // 5)]

    model = build_model()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(output_path, monitor="val_accuracy", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    ]
    model.fit(
        PairSequence(train_paths, args.steps_per_epoch, args.batch_size),
        validation_data=PairSequence(val_paths, args.val_steps, args.batch_size),
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )
    model.save(output_path)
    print(f"Saved model to {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
