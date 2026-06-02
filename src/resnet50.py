# =============================================================
# MODEL 4: ResNet50 with Transfer Learning
# Trains on dataset/train/
# Tests  on dataset/test/
# 4 Classes: h, l, m, vl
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
# 1. CONFIGURATION
# ─────────────────────────────────────────────
TRAIN_DIR   = "dataset/train"
TEST_DIR    = "dataset/test"
IMG_SIZE    = (224, 224)      # ResNet50 default
BATCH_SIZE  = 16
EPOCHS      = 50
NUM_CLASSES = 4
MODEL_NAME  = "ResNet50"
SEED        = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

print("="*55)
print(f"  MODEL : {MODEL_NAME}")
print(f"  TF    : {tf.__version__}")
print(f"  Train : {TRAIN_DIR}")
print(f"  Test  : {TEST_DIR}")
print("="*55)

# ─────────────────────────────────────────────
# 2. CHECK DATASET BALANCE
# ─────────────────────────────────────────────
def check_balance(train_dir, test_dir):
    print("\n── Dataset Balance Check ──")
    print(f"{'Class':<8} {'Train':>8} {'Test':>8}")
    print("─" * 26)
    for cls in sorted(os.listdir(train_dir)):
        train_path = os.path.join(train_dir, cls)
        test_path  = os.path.join(test_dir,  cls)
        if os.path.isdir(train_path):
            n_train = len(os.listdir(train_path))
            n_test  = len(os.listdir(test_path)) \
                      if os.path.exists(test_path) else 0
            print(f"{cls:<8} {n_train:>8} {n_test:>8}")
    print("─" * 26 + "\n")

# ─────────────────────────────────────────────
# 3. DATA LOADING
# ─────────────────────────────────────────────
def load_data(train_dir, test_dir,
              img_size, batch_size):
    """
    ResNet50 was trained on ImageNet.
    We use standard rescaling (1/255).
    Training set gets augmentation.
    Test set gets only rescaling.
    """

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.1,
        brightness_range=[0.8, 1.2],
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
        shuffle=False        # IMPORTANT: keep False
    )

    return train_ds, test_ds

# ─────────────────────────────────────────────
# 4. BUILD RESNET50 MODEL
# ─────────────────────────────────────────────
def build_resnet50(input_shape=(224, 224, 3),
                   num_classes=4):
    """
    Transfer Learning with ResNet50:

    ResNet50 uses Skip Connections (Residual Blocks):

    Input → Conv → BN → ReLU → Conv → BN → (+Input) → ReLU
                                              ↑
                                        Skip connection
                                        adds input directly
                                        to output

    This solves the vanishing gradient problem and
    allows training very deep networks (50 layers).

    PHASE 1 — Feature Extraction:
      Freeze all ResNet50 layers
      Train only new classification head

    PHASE 2 — Fine Tuning:
      Unfreeze last ResNet50 block (layer4)
      Retrain with very small learning rate
    """

    # Load ResNet50 WITHOUT top layers
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )

    # Freeze all layers for Phase 1
    base_model.trainable = False

    print(f"\nResNet50 base loaded.")
    print(f"Total layers : {len(base_model.layers)}")
    print(f"Phase 1      : All layers frozen")

    # Build full model
    inputs = tf.keras.Input(shape=input_shape)

    # Pass through frozen ResNet50
    # training=False keeps BatchNorm in inference mode
    x = base_model(inputs, training=False)

    # Global Average Pooling
    # Reduces (7 x 7 x 2048) → 2048
    x = layers.GlobalAveragePooling2D()(x)

    # Classification Head
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    # Output
    outputs = layers.Dense(
        num_classes, activation='softmax'
    )(x)

    model = Model(inputs, outputs,
                  name="ResNet50_Transfer")

    return model, base_model

# ─────────────────────────────────────────────
# 5. PHASE 1 — Feature Extraction
# ─────────────────────────────────────────────
def train_phase1(model, train_ds, test_ds,
                 epochs=25, model_name="ResNet50"):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=4,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            f"{model_name}_phase1_best.keras",
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=0
        )
    ]

    print(f"\n{'='*55}")
    print(f"  PHASE 1 : Feature Extraction")
    print(f"  Frozen ResNet50 + Training head only")
    print(f"  LR      : 1e-3")
    print(f"{'='*55}\n")

    start = time.time()

    history1 = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    t = time.time() - start
    print(f"\nPhase 1 done in {t:.2f} seconds")

    return history1, t

# ─────────────────────────────────────────────
# 6. PHASE 2 — Fine Tuning
# ─────────────────────────────────────────────
def train_phase2(model, base_model,
                 train_ds, test_ds,
                 epochs=25,
                 model_name="ResNet50"):
    """
    Unfreeze the last convolutional block of ResNet50.
    ResNet50 has 5 blocks (conv1, conv2_x, conv3_x,
    conv4_x, conv5_x). We unfreeze conv5_x (last block).
    """

    # Unfreeze last 30 layers of ResNet50
    # These are the conv5_x block layers
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 30

    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # Count trainable layers
    trainable = sum(
        1 for l in base_model.layers if l.trainable
    )

    print(f"\n{'='*55}")
    print(f"  PHASE 2 : Fine Tuning")
    print(f"  Unfreezing last 30 ResNet50 layers")
    print(f"  Trainable base layers : {trainable}")
    print(f"  LR : 1e-5 (very small for fine-tuning)")
    print(f"{'='*55}\n")

    # Very small LR for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-5
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=4,
            min_lr=1e-8,
            verbose=1
        ),
        ModelCheckpoint(
            f"{model_name}_best.keras",
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
    ]

    start = time.time()

    history2 = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    t = time.time() - start
    print(f"\nPhase 2 done in {t:.2f} seconds")

    return history2, t

# ─────────────────────────────────────────────
# 7. PLOT COMBINED HISTORY
# ─────────────────────────────────────────────
def plot_combined_history(history1, history2,
                          model_name="ResNet50"):

    acc      = (history1.history['accuracy'] +
                history2.history['accuracy'])
    val_acc  = (history1.history['val_accuracy'] +
                history2.history['val_accuracy'])
    loss     = (history1.history['loss'] +
                history2.history['loss'])
    val_loss = (history1.history['val_loss'] +
                history2.history['val_loss'])

    p1_end = len(history1.history['accuracy'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(acc,     color='steelblue',
                 label='Train Accuracy', lw=2)
    axes[0].plot(val_acc, color='orangered',
                 label='Test Accuracy',  lw=2)
    axes[0].axvline(
        x=p1_end, color='green',
        linestyle='--',
        label=f'Fine-tune starts (ep {p1_end})'
    )
    axes[0].set_title(f"{model_name} — Accuracy",
                      fontsize=12)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(loss,     color='steelblue',
                 label='Train Loss', lw=2)
    axes[1].plot(val_loss, color='orangered',
                 label='Test Loss',  lw=2)
    axes[1].axvline(
        x=p1_end, color='green',
        linestyle='--',
        label=f'Fine-tune starts (ep {p1_end})'
    )
    axes[1].set_title(f"{model_name} — Loss",
                      fontsize=12)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(
        f"{model_name} Training History\n"
        f"Phase 1: Feature Extraction | "
        f"Phase 2: Fine Tuning",
        fontsize=11, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(
        f"training_history_{model_name}.png", dpi=150
    )
    plt.show()
    print(f"Training history saved.")

# ─────────────────────────────────────────────
# 8. EVALUATION
# ─────────────────────────────────────────────
def evaluate_model(model, test_ds,
                   model_name="ResNet50"):

    class_names = list(test_ds.class_indices.keys())
    print(f"\nEvaluating {model_name}...")
    print(f"Classes : {class_names}")

    test_start   = time.time()
    y_pred_probs = model.predict(test_ds, verbose=1)
    test_time    = time.time() - test_start

    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_ds.classes

    # Show prediction distribution
    unique, counts = np.unique(
        y_pred, return_counts=True
    )
    print("\nPrediction distribution:")
    for u, c in zip(unique, counts):
        print(f"  {class_names[u]} : {c} predictions")

    accuracy = accuracy_score(y_true, y_pred) * 100
    f1       = f1_score(
        y_true, y_pred, average='weighted'
    ) * 100

    print(f"\n{'='*45}")
    print(f"  Overall Accuracy   : {accuracy:.2f}%")
    print(f"  F1 Score (weighted): {f1:.2f}%")
    print(f"  Test Time          : {test_time:.2f}s")
    print(f"{'='*45}")

    # Classification Report
    report = classification_report(
        y_true, y_pred,
        target_names=class_names
    )
    print("\nDetailed Classification Report:")
    print("─" * 55)
    print(report)

    with open(
        f"classification_report_{model_name}.txt", "w"
    ) as f:
        f.write(f"Model    : {model_name}\n")
        f.write(f"Accuracy : {accuracy:.2f}%\n")
        f.write(f"F1 Score : {f1:.2f}%\n\n")
        f.write(report)
    print("Classification report saved.")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor='gray'
    )
    plt.title(
        f"Confusion Matrix — {model_name}\n"
        f"Accuracy: {accuracy:.2f}%",
        fontsize=13, fontweight='bold'
    )
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label",      fontsize=11)
    plt.tight_layout()
    plt.savefig(
        f"confusion_matrix_{model_name}.png", dpi=150
    )
    plt.show()
    print("Confusion matrix saved.")

    # Per-Class Accuracy
    per_class_acc = (
        cm.diagonal() / cm.sum(axis=1) * 100
    )

    plt.figure(figsize=(7, 4))
    bars = plt.bar(
        class_names,
        per_class_acc,
        color=['steelblue','orangered',
               'seagreen','purple'],
        edgecolor='black',
        alpha=0.85
    )
    for bar, val in zip(bars, per_class_acc):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f'{val:.1f}%',
            ha='center', va='bottom', fontsize=10
        )
    plt.title(
        f"Per-Class Accuracy — {model_name}",
        fontsize=12
    )
    plt.xlabel("Class")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 115)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        f"per_class_accuracy_{model_name}.png", dpi=150
    )
    plt.show()

    test_loss, _ = model.evaluate(
        test_ds, verbose=0
    )

    return (accuracy, f1, test_time,
            test_loss, per_class_acc, class_names)

# ─────────────────────────────────────────────
# 9. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # Step 0: Check folders
    if not os.path.exists(TRAIN_DIR):
        raise FileNotFoundError(
            f"Not found: {TRAIN_DIR}"
        )
    if not os.path.exists(TEST_DIR):
        raise FileNotFoundError(
            f"Not found: {TEST_DIR}"
        )

    # Step 1: Check balance
    check_balance(TRAIN_DIR, TEST_DIR)

    # Step 2: Load data
    print("Step 2: Loading data...")
    train_ds, test_ds = load_data(
        TRAIN_DIR, TEST_DIR,
        IMG_SIZE, BATCH_SIZE
    )
    class_names = list(train_ds.class_indices.keys())
    print(f"Classes : {class_names}")
    print(f"Train   : {train_ds.samples} images")
    print(f"Test    : {test_ds.samples}  images")

    # Step 3: Build model
    print("\nStep 3: Building ResNet50...")
    model, base_model = build_resnet50(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        num_classes=NUM_CLASSES
    )
    model.summary()

    # Step 4: Phase 1
    print("\nStep 4: Phase 1 Training...")
    train_start_total = time.time()

    history1, t1 = train_phase1(
        model, train_ds, test_ds,
        epochs=25,
        model_name=MODEL_NAME
    )

    # Step 5: Phase 2
    print("\nStep 5: Phase 2 Fine Tuning...")
    history2, t2 = train_phase2(
        model, base_model,
        train_ds, test_ds,
        epochs=25,
        model_name=MODEL_NAME
    )

    total_train_time = time.time() - train_start_total
    print(f"\nTotal Training Time : {total_train_time:.2f}s")
    print(f"Phase 1 Time        : {t1:.2f}s")
    print(f"Phase 2 Time        : {t2:.2f}s")

    # Step 6: Plot
    print("\nStep 6: Plotting history...")
    plot_combined_history(
        history1, history2, MODEL_NAME
    )

    # Step 7: Evaluate
    print("\nStep 7: Evaluating...")
    (accuracy, f1, test_time,
     test_loss, per_class_acc,
     class_names) = evaluate_model(
        model, test_ds, MODEL_NAME
    )

    # Step 8: Save results
    results = {
        "Model"          : [MODEL_NAME],
        "Accuracy (%)"   : [round(accuracy,       2)],
        "F1 Score (%)"   : [round(f1,             2)],
        "Test Loss"      : [round(test_loss,       4)],
        "Train Time (s)" : [round(total_train_time,2)],
        "Test Time (s)"  : [round(test_time,       2)],
    }
    for cls, acc_val in zip(class_names, per_class_acc):
        results[f"Acc_{cls} (%)"] = [round(acc_val, 2)]

    df = pd.DataFrame(results)
    df.to_csv(
        f"results_{MODEL_NAME}.csv", index=False
    )

    print(f"\n{'='*55}")
    print("  FINAL RESULTS SUMMARY")
    print(f"{'='*55}")
    print(df.to_string(index=False))

    print(f"\nFiles saved:")
    print(f"  confusion_matrix_{MODEL_NAME}.png")
    print(f"  per_class_accuracy_{MODEL_NAME}.png")
    print(f"  training_history_{MODEL_NAME}.png")
    print(f"  classification_report_{MODEL_NAME}.txt")
    print(f"  results_{MODEL_NAME}.csv")
    print(f"  {MODEL_NAME}_best.keras")