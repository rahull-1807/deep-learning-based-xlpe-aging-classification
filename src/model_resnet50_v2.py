# =============================================================
# MODEL 4: ResNet50 — STABLE VERSION
# Fixes instability seen in training graph
# =============================================================

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (EarlyStopping,
                                        ModelCheckpoint,
                                        ReduceLROnPlateau)
from sklearn.metrics import (classification_report,
                             confusion_matrix,
                             accuracy_score,
                             f1_score)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
TRAIN_DIR   = "dataset/train"
TEST_DIR    = "dataset/test"
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 16
NUM_CLASSES = 4
MODEL_NAME  = "ResNet50"
SEED        = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
def load_data(train_dir, test_dir,
              img_size, batch_size):

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.05,
        height_shift_range=0.05,
        horizontal_flip=True,
        zoom_range=0.05,
        fill_mode='nearest'
    )

    test_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0
    )

    train_ds = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=SEED
    )

    test_ds = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False
    )

    return train_ds, test_ds

# ─────────────────────────────────────────────
# BUILD MODEL
# ─────────────────────────────────────────────
def build_resnet50(input_shape=(224, 224, 3),
                   num_classes=4):

    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(
        num_classes, activation='softmax'
    )(x)

    model = Model(inputs, outputs)
    return model, base_model

# ─────────────────────────────────────────────
# PHASE 1
# ─────────────────────────────────────────────
def phase1(model, train_ds, test_ds, model_name):

    # KEY FIX: smaller LR = stable training
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-4   # ← was 1e-3
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    cb = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            mode='max', verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5, patience=5,
            min_lr=1e-8, verbose=1
        ),
        ModelCheckpoint(
            f"{model_name}_phase1.keras",
            monitor='val_accuracy',
            save_best_only=True,
            mode='max', verbose=0
        )
    ]

    print("\n" + "="*55)
    print("  PHASE 1: Feature Extraction (LR=1e-4)")
    print("="*55)

    t0 = time.time()
    h  = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=30,
        callbacks=cb,
        verbose=1
    )
    t  = time.time() - t0
    print(f"Phase 1 done in {t:.1f}s")
    return h, t

# ─────────────────────────────────────────────
# PHASE 2
# ─────────────────────────────────────────────
def phase2(model, base_model,
           train_ds, test_ds, model_name):

    # Unfreeze last 30 layers
    base_model.trainable = True
    freeze_until = len(base_model.layers) - 30
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False

    # Very small LR for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-5   # very small
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    cb = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            mode='max', verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5, patience=5,
            min_lr=1e-9, verbose=1
        ),
        ModelCheckpoint(
            f"{model_name}_best.keras",
            monitor='val_accuracy',
            save_best_only=True,
            mode='max', verbose=1
        )
    ]

    print("\n" + "="*55)
    print("  PHASE 2: Fine Tuning (LR=1e-5)")
    print("="*55)

    t0 = time.time()
    h  = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=30,
        callbacks=cb,
        verbose=1
    )
    t = time.time() - t0
    print(f"Phase 2 done in {t:.1f}s")
    return h, t

# ─────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────
def plot_history(h1, h2, model_name):

    acc     = (h1.history['accuracy'] +
               h2.history['accuracy'])
    val_acc = (h1.history['val_accuracy'] +
               h2.history['val_accuracy'])
    loss    = (h1.history['loss'] +
               h2.history['loss'])
    val_loss= (h1.history['val_loss'] +
               h2.history['val_loss'])

    p1 = len(h1.history['accuracy'])

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))

    ax[0].plot(acc,     color='steelblue',
               label='Train', lw=2)
    ax[0].plot(val_acc, color='orangered',
               label='Test',  lw=2)
    ax[0].axvline(p1, color='green',
                  linestyle='--',
                  label=f'Fine-tune (ep {p1})')
    ax[0].set_title(f"{model_name} — Accuracy")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Accuracy")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(loss,     color='steelblue',
               label='Train', lw=2)
    ax[1].plot(val_loss, color='orangered',
               label='Test',  lw=2)
    ax[1].axvline(p1, color='green',
                  linestyle='--',
                  label=f'Fine-tune (ep {p1})')
    ax[1].set_title(f"{model_name} — Loss")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)

    plt.suptitle(
        f"{model_name} Training History",
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(
        f"training_history_{model_name}.png",
        dpi=150
    )
    plt.show()

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    print("\nLoading data...")
    train_ds, test_ds = load_data(
        TRAIN_DIR, TEST_DIR,
        IMG_SIZE, BATCH_SIZE
    )
    print(f"Train: {train_ds.samples} | "
          f"Test: {test_ds.samples}")

    print("\nBuilding ResNet50...")
    model, base = build_resnet50(
        input_shape=(224, 224, 3),
        num_classes=NUM_CLASSES
    )
    model.summary()

    t_start = time.time()

    h1, t1 = phase1(
        model, train_ds, test_ds, MODEL_NAME
    )
    h2, t2 = phase2(
        model, base,
        train_ds, test_ds, MODEL_NAME
    )

    total = time.time() - t_start

    plot_history(h1, h2, MODEL_NAME)

    print(f"\nTotal Training Time : {total:.1f}s")
    print(f"\nNow run:")
    print(f"  python evaluate_resnet50.py")
    print(f"to get confusion matrix and all metrics")