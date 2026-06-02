# =============================================================
# MODEL 2: VGG16 with Transfer Learning
# For XLPE Cable Aging Classification using RP Images
# 4 Classes: m, vl, h, l
# =============================================================

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

import tensorflow as tf
from tensorflow.keras import layers, models, Model
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────
TRAIN_DIR    = "dataset/train"
TEST_DIR     = "dataset/test"
IMG_SIZE     = (224, 224)
BATCH_SIZE   = 30
EPOCHS       = 50
NUM_CLASSES  = 4
MODEL_NAME   = "VGG16"
SEED         = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

print("="*55)
print(f"  MODEL: {MODEL_NAME}")
print(f"  TensorFlow version: {tf.__version__}")
print("="*55)

# ─────────────────────────────────────────────
# 2. DATA LOADING
# ─────────────────────────────────────────────
def load_data(train_dir, test_dir, img_size, batch_size, seed=42):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.05,
        height_shift_range=0.05,
        horizontal_flip=True,
        zoom_range=0.05
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_ds = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        seed=seed,
        shuffle=True
    )

    val_ds = val_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        seed=seed,
        shuffle=False
    )

    return train_ds, val_ds

# ─────────────────────────────────────────────
# 3. BUILD VGG16 MODEL
# ─────────────────────────────────────────────
def build_vgg16(input_shape=(224, 224, 3), num_classes=4):
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return Model(inputs, outputs, name="VGG16_Transfer"), base_model

# ─────────────────────────────────────────────
# 4. PHASE 1 TRAINING
# ─────────────────────────────────────────────
def train_phase1(model, train_ds, val_ds, epochs=25, model_name="VGG16"):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7, verbose=1),
        ModelCheckpoint(f"{model_name}_phase1_best.keras", monitor='val_accuracy', save_best_only=True, verbose=0)
    ]

    start = time.time()
    history1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)
    return history1, time.time() - start

# ─────────────────────────────────────────────
# 5. PHASE 2 TRAINING
# ─────────────────────────────────────────────
def train_phase2(model, base_model, train_ds, val_ds, epochs=25, model_name="VGG16"):
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 4
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-8, verbose=1),
        ModelCheckpoint(f"{model_name}_best.keras", monitor='val_accuracy', save_best_only=True, verbose=0)
    ]

    start = time.time()
    history2 = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)
    return history2, time.time() - start

# ─────────────────────────────────────────────
# 6. PLOT TRAINING HISTORY
# ─────────────────────────────────────────────
def plot_combined_history(history1, history2, model_name="VGG16"):
    acc = history1.history['accuracy'] + history2.history['accuracy']
    val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
    loss = history1.history['loss'] + history2.history['loss']
    val_loss = history1.history['val_loss'] + history2.history['val_loss']
    phase1_end = len(history1.history['accuracy'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(acc, label='Train Accuracy', color='steelblue')
    axes[0].plot(val_acc, label='Val Accuracy', color='orangered')
    axes[0].axvline(x=phase1_end, color='green', linestyle='--', label='Fine-tuning starts')
    axes[0].set_title(f"{model_name} — Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(loss, label='Train Loss', color='steelblue')
    axes[1].plot(val_loss, label='Val Loss', color='orangered')
    axes[1].axvline(x=phase1_end, color='green', linestyle='--', label='Fine-tuning starts')
    axes[1].set_title(f"{model_name} — Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"training_history_{model_name}.png", dpi=150)
    plt.close()

# ─────────────────────────────────────────────
# 7. EVALUATION
# ─────────────────────────────────────────────
def evaluate_model(model, val_ds, model_name="VGG16"):
    class_names = list(val_ds.class_indices.keys())
    test_start = time.time()
    y_pred_probs = model.predict(val_ds, verbose=1)
    test_time = time.time() - test_start

    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_ds.classes

    accuracy = accuracy_score(y_true, y_pred) * 100
    f1 = f1_score(y_true, y_pred, average='weighted') * 100

    report = classification_report(y_true, y_pred, target_names=class_names)
    with open(f"classification_report_{model_name}.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    plt.savefig(f"confusion_matrix_{model_name}.png", dpi=150)
    plt.close()

    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    plt.figure(figsize=(7, 4))
    bars = plt.bar(class_names, per_class_acc, color=['steelblue','orangered','seagreen','purple'], edgecolor='black')
    for bar, val in zip(bars, per_class_acc):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}%', ha='center', va='bottom')
    plt.title(f"Per-Class Accuracy — {model_name}")
    plt.ylim(0, 115)
    plt.tight_layout()
    plt.savefig(f"per_class_accuracy_{model_name}.png", dpi=150)
    plt.close()

    val_loss, _ = model.evaluate(val_ds, verbose=0)
    return accuracy, f1, test_time, val_loss, per_class_acc, class_names

# ─────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    train_ds, val_ds = load_data(TRAIN_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE)
    class_names = list(val_ds.class_indices.keys())

    model, base_model = build_vgg16(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=NUM_CLASSES)
    
    train_start_total = time.time()
    history1, time_p1 = train_phase1(model, train_ds, val_ds, epochs=25, model_name=MODEL_NAME)
    history2, time_p2 = train_phase2(model, base_model, train_ds, val_ds, epochs=25, model_name=MODEL_NAME)
    total_train_time = time.time() - train_start_total

    plot_combined_history(history1, history2, MODEL_NAME)
    accuracy, f1, test_time, val_loss, per_class_acc, class_names = evaluate_model(model, val_ds, MODEL_NAME)

    results = {
        "Model": [MODEL_NAME],
        "Accuracy (%)": [round(accuracy, 2)],
        "F1 Score (%)": [round(f1, 2)],
        "Val Loss": [round(val_loss, 4)],
        "Train Time (s)": [round(total_train_time, 2)],
        "Test Time (s)": [round(test_time, 2)],
    }
    for cls, acc_val in zip(class_names, per_class_acc):
        results[f"Acc_{cls} (%)"] = [round(acc_val, 2)]

    pd.DataFrame(results).to_csv(f"results_{MODEL_NAME}.csv", index=False)
    print("Execution complete. All files saved.")