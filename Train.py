"""
train.py — training script for the ALL leukemia CNN detector.

Dataset structure (C-NMC 2019 or compatible):
  data/
    train/
      ALL/      ← blast images (leukemia positive)
      Normal/   ← healthy lymphocyte images
    val/
      ALL/
      Normal/

Usage:
  python train.py --data_dir ./data --epochs 20 --batch_size 32
"""

import argparse
import os

import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import build_model, save_model, unfreeze_for_fine_tuning, IMG_SIZE


# ── Data augmentation ─────────────────────────────────────────────────────────
def get_generators(data_dir: str, batch_size: int):
    train_aug = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode="nearest",
    )
    val_aug = ImageDataGenerator()   # no augmentation for validation

    train_gen = train_aug.flow_from_directory(
        os.path.join(data_dir, "train"),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode="sparse",
        shuffle=True,
        classes=["Normal", "ALL"],   # index 0 = Normal, 1 = ALL
    )
    val_gen = val_aug.flow_from_directory(
        os.path.join(data_dir, "val"),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode="sparse",
        shuffle=False,
        classes=["Normal", "ALL"],
    )
    return train_gen, val_gen


# ── Class weights (handle imbalance) ─────────────────────────────────────────
def compute_class_weights(train_gen):
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np
    labels = train_gen.classes
    weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    return dict(enumerate(weights))


# ── Training ──────────────────────────────────────────────────────────────────
def train(data_dir: str, epochs: int, batch_size: int, fine_tune_epochs: int):
    train_gen, val_gen = get_generators(data_dir, batch_size)
    class_weights      = compute_class_weights(train_gen)

    print(f"[train] Classes: {train_gen.class_indices}")
    print(f"[train] Class weights: {class_weights}")

    model, base_model, fine_tune_at = build_model(fine_tune_at=100)
    model.summary()

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy"),
        ModelCheckpoint("saved_model/best_phase1.keras", save_best_only=True, monitor="val_accuracy"),
        ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-7),
        TensorBoard(log_dir="logs/phase1"),
    ]

    # ── Phase 1: train only the classification head ───────────────────────────
    print("\n[train] === Phase 1: Training head (base frozen) ===")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # ── Phase 2: fine-tune top ResNet layers ──────────────────────────────────
    print("\n[train] === Phase 2: Fine-tuning top ResNet layers ===")
    model = unfreeze_for_fine_tuning(model, base_model, fine_tune_at)

    callbacks2 = [
        EarlyStopping(patience=7, restore_best_weights=True, monitor="val_accuracy"),
        ModelCheckpoint("saved_model/best_phase2.keras", save_best_only=True, monitor="val_accuracy"),
        ReduceLROnPlateau(factor=0.3, patience=3, min_lr=1e-8),
        TensorBoard(log_dir="logs/phase2"),
    ]

    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=fine_tune_epochs,
        class_weight=class_weights,
        callbacks=callbacks2,
    )

    save_model(model)

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\n[train] === Final Evaluation on Validation Set ===")
    loss, acc = model.evaluate(val_gen, verbose=1)
    print(f"[train] Val Loss: {loss:.4f}  |  Val Accuracy: {acc:.4f}")

    return model


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",         type=str, default="./data")
    parser.add_argument("--epochs",           type=int, default=20)
    parser.add_argument("--fine_tune_epochs", type=int, default=10)
    parser.add_argument("--batch_size",       type=int, default=32)
    args = parser.parse_args()

    train(args.data_dir, args.epochs, args.batch_size, args.fine_tune_epochs)
    