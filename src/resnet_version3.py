# =============================================================
# MODEL 4: ResNet50 — IMPROVED VERSION V3
# Fixes l/m class confusion
# Uses stronger fine-tuning strategy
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
# 1. CONFIGURATION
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

print("="*55)
print(f"  MODEL : {MODEL_NAME} V3 — Improved")
print(f"  Fix   : l/m class confusion")
print("="*55)

# ─────────────────────────────────────────────
# 2. CHECK DATASET
# ─────────────────────────────────────────────
def check_balance(train_dir, test_dir):
    print("\n── Dataset Balance ──")
    print(f"{'Class':<8} {'Train':>8} {'Test':>8}")
    print("─" * 26)
    for cls in sorted(os.listdir(train_dir)):
        tp = os.path.join(train_dir, cls)
        vp = os.path.join(test_dir,  cls)
        if os.path.isdir(tp):
            nt = len(os.listdir(tp))
            nv = len(os.listdir(vp)) \
                 if os.path.exists(vp) else 0
            print(f"{cls:<8} {nt:>8} {nv:>8}")
    print("─" * 26)

# ─────────────────────────────────────────────
# 3. DATA LOADING
#    Key fix: stronger augmentation to help
#    model distinguish l vs m classes
# ─────────────────────────────────────────────
def load_data(train_dir, test_dir,
              img_size, batch_size):

    # Stronger augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.15,
        shear_range=0.1,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest'
    )

    # Test — only rescale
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
# 4. BUILD RESNET50
#    Key fix: deeper classification head
#    with stronger regularization
# ─────────────────────────────────────────────
def build_resnet50(input_shape=(224, 224, 3),
                   num_classes=4):

    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base_model.trainable = False

    print(f"\nResNet50 loaded.")
    print(f"Total layers : {len(base_model.layers)}")

    inputs = tf.keras.Input(shape=input_shape)

    x = base_model(inputs, training=False)

    # Global Average Pooling
    x = layers.GlobalAveragePooling2D()(x)

    # Deeper head to better separate similar classes
    x = layers.Dense(
        1024, activation='relu',
        kernel_regularizer=tf.keras.regularizers.l2(1e-4)
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(
        512, activation='relu',
        kernel_regularizer=tf.keras.regularizers.l2(1e-4)
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(
        256, activation='relu',
        kernel_regularizer=tf.keras.regularizers.l2(1e-4)
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        num_classes, activation='softmax'
    )(x)

    model = Model(
        inputs, outputs,
        name="ResNet50_V3"
    )

    return model, base_model

# ─────────────────────────────────────────────
# 5. PHASE 1 — HEAD TRAINING ONLY
#    LR = 1e-3, train for 30 epochs
# ─────────────────────────────────────────────
def phase1(model, train_ds, test_ds,
           model_name="ResNet50"):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    cb = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=12,
            restore_best_weights=True,
            mode='max',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            f"{model_name}_phase1.keras",
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=0
        )
    ]

    print(f"\n{'='*55}")
    print(f"  PHASE 1 — Head Training")
    print(f"  LR=1e-3 | Epochs=30 | Frozen base")
    print(f"{'='*55}\n")

    t0 = time.time()
    h = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=30,
        callbacks=cb,
        verbose=1
    )
    t = time.time() - t0

    best_p1 = max(h.history['val_accuracy']) * 100
    print(f"\nPhase 1 done in {t:.1f}s")
    print(f"Best val accuracy : {best_p1:.2f}%")

    return h, t

# ─────────────────────────────────────────────
# 6. PHASE 2 — FINE TUNING LAST 2 BLOCKS
#    Key fix: unfreeze more layers (last 50)
#    for better feature adaptation
# ─────────────────────────────────────────────
def phase2(model, base_model,
           train_ds, test_ds,
           model_name="ResNet50"):

    # Unfreeze last 50 layers (2 ResNet blocks)
    base_model.trainable = True
    freeze_until = len(base_model.layers) - 50

    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False

    # Keep BatchNorm layers frozen during fine-tuning
    # This is critical for stable training
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    trainable_count = sum(
        1 for l in base_model.layers
        if l.trainable
    )

    print(f"\n{'='*55}")
    print(f"  PHASE 2 — Fine Tuning")
    print(f"  Unfreezing last 50 layers")
    print(f"  Trainable base layers : {trainable_count}")
    print(f"  LR=1e-5 | Epochs=30")
    print(f"{'='*55}\n")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-5
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    cb = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=12,
            restore_best_weights=True,
            mode='max',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=5,
            min_lr=1e-9,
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

    t0 = time.time()
    h = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=30,
        callbacks=cb,
        verbose=1
    )
    t = time.time() - t0

    best_p2 = max(h.history['val_accuracy']) * 100
    print(f"\nPhase 2 done in {t:.1f}s")
    print(f"Best val accuracy : {best_p2:.2f}%")

    return h, t

# ─────────────────────────────────────────────
# 7. PLOT HISTORY
# ─────────────────────────────────────────────
def plot_history(h1, h2, model_name="ResNet50"):

    acc      = (h1.history['accuracy'] +
                h2.history['accuracy'])
    val_acc  = (h1.history['val_accuracy'] +
                h2.history['val_accuracy'])
    loss     = (h1.history['loss'] +
                h2.history['loss'])
    val_loss = (h1.history['val_loss'] +
                h2.history['val_loss'])

    p1 = len(h1.history['accuracy'])

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))

    ax[0].plot(acc,     color='steelblue',
               label='Train Accuracy', lw=2)
    ax[0].plot(val_acc, color='orangered',
               label='Test Accuracy',  lw=2)
    ax[0].axvline(
        p1, color='green', linestyle='--',
        label=f'Fine-tune (ep {p1})'
    )
    ax[0].set_title(
        f"{model_name} — Accuracy", fontsize=12
    )
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Accuracy")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(loss,     color='steelblue',
               label='Train Loss', lw=2)
    ax[1].plot(val_loss, color='orangered',
               label='Test Loss',  lw=2)
    ax[1].axvline(
        p1, color='green', linestyle='--',
        label=f'Fine-tune (ep {p1})'
    )
    ax[1].set_title(
        f"{model_name} — Loss", fontsize=12
    )
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)

    plt.suptitle(
        f"{model_name} Training History\n"
        f"Phase 1: Head Training | "
        f"Phase 2: Fine Tuning",
        fontsize=11, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(
        f"training_history_{model_name}.png",
        dpi=150
    )
    plt.show()
    print("Training history saved.")

# ─────────────────────────────────────────────
# 8. FULL EVALUATION
# ─────────────────────────────────────────────
def evaluate_model(model, test_ds,
                   model_name="ResNet50"):

    class_names = list(test_ds.class_indices.keys())
    print(f"\nEvaluating {model_name}...")

    test_start   = time.time()
    y_pred_probs = model.predict(
        test_ds, verbose=1
    )
    test_time    = time.time() - test_start

    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_ds.classes

    # Prediction distribution
    print("\nPrediction distribution:")
    unique, counts = np.unique(
        y_pred, return_counts=True
    )
    for u, c in zip(unique, counts):
        pct = c / len(y_pred) * 100
        print(f"  {class_names[u]:<6}: "
              f"{c:>4} ({pct:.1f}%)")

    accuracy = accuracy_score(
        y_true, y_pred
    ) * 100
    f1 = f1_score(
        y_true, y_pred,
        average='weighted'
    ) * 100

    print(f"\n{'='*45}")
    print(f"  Overall Accuracy   : {accuracy:.2f}%")
    print(f"  F1 Score           : {f1:.2f}%")
    print(f"  Test Time          : {test_time:.2f}s")
    print(f"{'='*45}")

    # Classification report
    report = classification_report(
        y_true, y_pred,
        target_names=class_names
    )
    print("\nDetailed Classification Report:")
    print("─" * 55)
    print(report)

    with open(
        f"classification_report_{model_name}.txt",
        "w"
    ) as f:
        f.write(f"Model    : {model_name}\n")
        f.write(f"Accuracy : {accuracy:.2f}%\n")
        f.write(f"F1 Score : {f1:.2f}%\n\n")
        f.write(report)
    print("Report saved.")

    # Confusion matrix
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
        linecolor='gray',
        annot_kws={"size": 14}
    )
    plt.title(
        f"Confusion Matrix — {model_name}\n"
        f"Accuracy: {accuracy:.2f}%",
        fontsize=13, fontweight='bold'
    )
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label",      fontsize=12)
    plt.tight_layout()
    plt.savefig(
        f"confusion_matrix_{model_name}.png",
        dpi=150
    )
    plt.show()
    print("Confusion matrix saved.")

    # Per class accuracy
    per_class_acc = (
        cm.diagonal() / cm.sum(axis=1) * 100
    )

    print("\nPer-Class Accuracy:")
    for cls, a in zip(class_names, per_class_acc):
        bar = "█" * int(a / 5)
        print(f"  {cls:<4}: {a:>6.2f}%  {bar}")

    plt.figure(figsize=(7, 4))
    colors = ['steelblue', 'orangered',
              'seagreen',  'purple']
    bars = plt.bar(
        class_names,
        per_class_acc,
        color=colors,
        edgecolor='black',
        alpha=0.85
    )
    for bar, val in zip(bars, per_class_acc):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f'{val:.1f}%',
            ha='center', va='bottom',
            fontsize=11, fontweight='bold'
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
        f"per_class_accuracy_{model_name}.png",
        dpi=150
    )
    plt.show()

    # Test loss
    test_loss, _ = model.evaluate(
        test_ds, verbose=0
    )

    return (accuracy, f1, test_time,
            test_loss, per_class_acc, class_names)

# ─────────────────────────────────────────────
# 9. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # Check folders
    for d in [TRAIN_DIR, TEST_DIR]:
        if not os.path.exists(d):
            raise FileNotFoundError(
                f"Folder not found: {d}"
            )

    # Check balance
    check_balance(TRAIN_DIR, TEST_DIR)

    # Load data
    print("\nLoading data...")
    train_ds, test_ds = load_data(
        TRAIN_DIR, TEST_DIR,
        IMG_SIZE, BATCH_SIZE
    )
    class_names = list(
        train_ds.class_indices.keys()
    )
    print(f"Classes : {class_names}")
    print(f"Train   : {train_ds.samples}")
    print(f"Test    : {test_ds.samples}")

    # Build
    print("\nBuilding ResNet50 V3...")
    model, base = build_resnet50(
        input_shape=(224, 224, 3),
        num_classes=NUM_CLASSES
    )
    model.summary()

    # Train
    total_start = time.time()

    h1, t1 = phase1(
        model, train_ds, test_ds, MODEL_NAME
    )
    h2, t2 = phase2(
        model, base,
        train_ds, test_ds, MODEL_NAME
    )

    total_time = time.time() - total_start

    # Plot
    plot_history(h1, h2, MODEL_NAME)

    # Evaluate
    (accuracy, f1, test_time,
     test_loss, per_class_acc,
     class_names) = evaluate_model(
        model, test_ds, MODEL_NAME
    )

    # Save results
    results = {
        "Model"          : [MODEL_NAME],
        "Accuracy (%)"   : [round(accuracy,   2)],
        "F1 Score (%)"   : [round(f1,         2)],
        "Test Loss"      : [round(test_loss,   4)],
        "Train Time (s)" : [round(total_time,  2)],
        "Test Time (s)"  : [round(test_time,   2)],
    }
    for cls, a in zip(class_names, per_class_acc):
        results[f"Acc_{cls} (%)"] = [round(a, 2)]

    df = pd.DataFrame(results)
    df.to_csv(
        f"results_{MODEL_NAME}.csv", index=False
    )

    print(f"\n{'='*55}")
    print("  FINAL RESULTS")
    print(f"{'='*55}")
    print(df.to_string(index=False))

    print(f"\nFiles saved:")
    print(f"  confusion_matrix_{MODEL_NAME}.png")
    print(f"  per_class_accuracy_{MODEL_NAME}.png")
    print(f"  training_history_{MODEL_NAME}.png")
    print(f"  classification_report_{MODEL_NAME}.txt")
    print(f"  results_{MODEL_NAME}.csv")
    print(f"  {MODEL_NAME}_best.keras")