# =============================================================
# MODEL 1: Custom CNN (RPCNNet-style)
# For XLPE Cable Aging Classification using RP Images
# 4 Classes: m, vl, h, l
# =============================================================

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score)
from sklearn.model_selection import KFold
import pandas as pd

# ─────────────────────────────────────────────
# 1. CONFIGURATION  —  edit paths here
# ─────────────────────────────────────────────
DATASET_DIR   = "dataset"        # folder containing m/, vl/, h/, l/
IMG_SIZE      = (224, 224)       # all models use 224×224
BATCH_SIZE    = 30
EPOCHS        = 50
NUM_CLASSES   = 4
CLASS_NAMES   = sorted(os.listdir(DATASET_DIR))  # ['h','l','m','vl']
MODEL_NAME    = "CustomCNN"
SEED          = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

print(f"Classes found: {CLASS_NAMES}")
print(f"TensorFlow version: {tf.__version__}")

# ─────────────────────────────────────────────
# 2. DATA LOADING HELPER
# ─────────────────────────────────────────────
def load_dataset(dataset_dir, img_size, validation_split=0.2, seed=42):
    """
    Loads images from folder structure and returns
    train + validation datasets.
    """
    datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,          # normalize pixel values to [0,1]
        rotation_range=10,             # slight augmentation
        width_shift_range=0.05,
        height_shift_range=0.05,
        horizontal_flip=True,
        validation_split=validation_split
    )

    train_ds = datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        seed=seed,
        shuffle=True
    )

    val_ds = datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        seed=seed,
        shuffle=False
    )

    return train_ds, val_ds

# ─────────────────────────────────────────────
# 3. CUSTOM CNN ARCHITECTURE  (RPCNNet-style)
#    4 Conv layers, 3 MaxPool, 2 Dense, Dropout
# ─────────────────────────────────────────────
def build_custom_cnn(input_shape=(224, 224, 3), num_classes=4):
    """
    Architecture mirrors RPCNNet from the paper:
    CL1(64) → CL2(32) → MP1 → CL3(16) → MP2 → CL4(8) → MP3
    → Dropout(0.5) → Dense(512) → Dense(num_classes) → Softmax
    """
    model = models.Sequential([
        # ── Convolutional Block 1 ──
        layers.Conv2D(64, (4, 4), strides=1, activation='relu',
                      padding='same', input_shape=input_shape),
        layers.Conv2D(32, (4, 4), strides=1, activation='relu',
                      padding='same'),
        layers.MaxPooling2D(pool_size=(2, 2), strides=2),

        # ── Convolutional Block 2 ──
        layers.Conv2D(16, (4, 4), strides=1, activation='relu',
                      padding='same'),
        layers.MaxPooling2D(pool_size=(2, 2), strides=2),

        # ── Convolutional Block 3 ──
        layers.Conv2D(8, (4, 4), strides=1, activation='relu',
                      padding='same'),
        layers.MaxPooling2D(pool_size=(2, 2), strides=2),

        # ── Dropout to prevent overfitting ──
        layers.Flatten(),
        layers.Dropout(0.3),

        # ── Fully Connected Layers ──
        layers.Dense(512, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model

# ─────────────────────────────────────────────
# 4. COMPILE & TRAIN
# ─────────────────────────────────────────────
def compile_and_train(model, train_ds, val_ds, epochs=50,
                      model_name="model"):
    """
    Compiles with Adam optimizer (tuned hyperparameters from paper),
    trains, and returns history + timing.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate = 0.0001,     # tuned value from paper (Table III)
            beta_1=0.865              # momentum from paper
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(f"{model_name}_best.keras",
                        monitor='val_accuracy',
                        save_best_only=True, verbose=0)
    ]

    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"{'='*50}")

    train_start = time.time()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    train_time = time.time() - train_start
    print(f"\nTraining completed in {train_time:.2f} seconds")

    return history, train_time

# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────
def evaluate_model(model, val_ds, class_names, model_name="model"):
    """
    Evaluates the model: accuracy, confusion matrix,
    classification report. Returns test time.
    """
    print(f"\nEvaluating {model_name}...")

    # Collect all predictions
    y_true, y_pred = [], []

    test_start = time.time()

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels, axis=1))
        y_pred.extend(np.argmax(preds,  axis=1))

    test_time = time.time() - test_start

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = accuracy_score(y_true, y_pred) * 100

    print(f"\n{'─'*40}")
    print(f"Overall Accuracy : {acc:.2f}%")
    print(f"Test Time        : {test_time:.2f} seconds")
    print(f"{'─'*40}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred,
                                target_names=class_names))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix — {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(f"confusion_matrix_{model_name}.png", dpi=150)
    plt.show()
    print(f"Confusion matrix saved as confusion_matrix_{model_name}.png")

    return acc, test_time

# ─────────────────────────────────────────────
# 6. PLOT TRAINING HISTORY
# ─────────────────────────────────────────────
def plot_history(history, model_name="model"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Accuracy
    axes[0].plot(history.history['accuracy'],
                 label='Train Accuracy', color='steelblue')
    axes[0].plot(history.history['val_accuracy'],
                 label='Val Accuracy',   color='orangered')
    axes[0].set_title(f"{model_name} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history['loss'],
                 label='Train Loss', color='steelblue')
    axes[1].plot(history.history['val_loss'],
                 label='Val Loss',   color='orangered')
    axes[1].set_title(f"{model_name} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"training_history_{model_name}.png", dpi=150)
    plt.show()
    print(f"Training history saved as training_history_{model_name}.png")

# ─────────────────────────────────────────────
# 7. MAIN — RUN EVERYTHING
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # — Load data —
    train_ds, val_ds = load_dataset(DATASET_DIR, IMG_SIZE)
    print(train_ds.class_indices)

    # — Build model —
    model = build_custom_cnn(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        num_classes=NUM_CLASSES
    )
    model.summary()
    model = tf.keras.models.load_model("CustomCNN_best.keras")
    # — Train —
    # history, train_time = compile_and_train(
    #     model, train_ds, val_ds,
    #     epochs=EPOCHS,
    #     model_name=MODEL_NAME
    # )

    # — Plot training curves —
    # plot_history(history, MODEL_NAME)

    # — Evaluate —
    accuracy, test_time = evaluate_model(
        model, val_ds, CLASS_NAMES, MODEL_NAME
    )

    # — Save results to CSV for later comparison —
    results = {
        "Model"        : [MODEL_NAME],
        "Accuracy (%)" : [round(accuracy, 2)],
        "Train Time (s)": [round(train_time, 2)],
        "Test Time (s)" : [round(test_time, 2)],
    }
    df = pd.DataFrame(results)
    df.to_csv(f"results_{MODEL_NAME}.csv", index=False)
    print(f"\nResults saved to results_{MODEL_NAME}.csv")
    print(df.to_string(index=False))