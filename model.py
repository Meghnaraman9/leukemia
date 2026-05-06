"""
model.py — CNN model for ALL leukemia detection.

Architecture: Transfer learning on ResNet50V2 (ImageNet weights)
              + custom classification head.

Dataset expected: C-NMC 2019  (or any binary: 0=Normal, 1=ALL)
  https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=52758223
"""

import os
import numpy as np

import tensorflow as tf
from keras import layers, Model
from keras.applications import ResNet50V2
from keras.applications.resnet_v2 import preprocess_input

# ── Constants ────────────────────────────────────────────────────────────────
IMG_SIZE    = 224          # ResNet50V2 default
NUM_CLASSES = 2            # 0 = Normal lymphocyte, 1 = ALL blast
CLASSES     = ["Normal", "ALL"]
MODEL_PATH  = "saved_model/all_detector.keras"


# ── Architecture ─────────────────────────────────────────────────────────────
def build_model(fine_tune_at: int = 100) -> Model:
    """
    Returns a compiled binary CNN.
    fine_tune_at: unfreeze ResNet layers from this index onward.
    """
    base = ResNet50V2(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )

    # Phase 1 – freeze entire base
    base.trainable = False

    inputs  = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x       = preprocess_input(inputs)           # built-in normalization
    x       = base(x, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.BatchNormalization()(x)
    x       = layers.Dense(256, activation="relu")(x)
    x       = layers.Dropout(0.4)(x)
    x       = layers.Dense(64, activation="relu")(x)
    x       = layers.Dropout(0.2)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs, outputs, name="ALL_Detector")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base, fine_tune_at


def unfreeze_for_fine_tuning(model: Model, base_model, fine_tune_at: int) -> Model:
    """
    Phase 2 – unfreeze top layers of ResNet for fine-tuning.
    Call this after initial training converges.
    """
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),   # smaller LR for fine-tune
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Load / Save ───────────────────────────────────────────────────────────────
def load_model() -> Model:
    """
    Load the saved model from disk.
    If no saved model exists, build a fresh untrained one (for dev/demo).
    """
    if os.path.exists(MODEL_PATH):
        print(f"[model] Loading weights from {MODEL_PATH}")
        return tf.keras.models.load_model(MODEL_PATH)

    print("[model] No saved model found — building fresh (untrained) model.")
    print("[model] Run train.py to train before real predictions.")
    model, _, _ = build_model()
    return model


def save_model(model: Model):
    os.makedirs("saved_model", exist_ok=True)
    model.save(MODEL_PATH)
    print(f"[model] Saved to {MODEL_PATH}")


# ── Inference ─────────────────────────────────────────────────────────────────
def predict_image(model: Model, img_array: np.ndarray):
    """
    img_array: preprocessed (1, 224, 224, 3) float32 array
    Returns: (label: str, confidence: float, probabilities: np.ndarray)
    """
    probs = model.predict(img_array, verbose=0)[0]   # shape (2,)
    class_idx  = int(np.argmax(probs))
    label      = CLASSES[class_idx]
    confidence = float(probs[class_idx])
    return label, confidence, probs