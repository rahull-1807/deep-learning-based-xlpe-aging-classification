# =============================================================
# MODEL 6: Custom ConvNeXt
# Based on: "A Novel Multilayer Functional Brain
# Connectivity-Based Motor Imagery Classification
# Model Using EEG Sensor Data" (IEEE Sensors Letters)
#
# Architecture from paper (Fig. 3):
# 3 stages: 56x56x96 → 28x28x192 → 14x14x384
# 3 ConvNeXt blocks per stage
# ~5.1M parameters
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
MODEL_NAME  = "ConvNeXt"
SEED        = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

print("="*55)
print(f"  MODEL : Custom {MODEL_NAME}")
print(f"  Paper : IEEE Sensors Letters 2026")
print(f"  Params: ~5.1M (lightweight)")
print(f"  Train : {TRAIN_DIR}")
print(f"  Test  : {TEST_DIR}")
print("="*55)

# ─────────────────────────────────────────────
# 2. CHECK DATASET
# ─────────────────────────────────────────────
def check_balance(train_dir, test_dir):
    print("\n── Dataset Balance ──")
    print(f"{'Class':<8} {'Train':>8} {'Test':>8}")
    print("─"*26)
    for cls in sorted(os.listdir(train_dir)):
        tp = os.path.join(train_dir, cls)
        vp = os.path.join(test_dir,  cls)
        if os.path.isdir(tp):
            nt = len(os.listdir(tp))
            nv = len(os.listdir(vp)) \
                 if os.path.exists(vp) else 0
            print(f"{cls:<8} {nt:>8} {nv:>8}")
    print("─"*26)

# ─────────────────────────────────────────────
# 3. DATA LOADING
# ─────────────────────────────────────────────
def load_data(train_dir, test_dir,
              img_size, batch_size):

    train_datagen = ImageDataGenerator(
        rescale=1.0/255.0,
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
        rescale=1.0/255.0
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
# 4. CONVNEXT BLOCK
#
# From paper equation (3):
# Y = x + Wb * σ(d_kxk(L(Wa*x)))
#
# Where:
# d_kxk = depthwise conv, kernel k=7
# L     = Layer Normalization
# σ     = GELU activation
# Wa    = channel expansion (1x1 conv x4)
# Wb    = channel reduction (1x1 conv)
# x +   = residual/skip connection
# ─────────────────────────────────────────────
def convnext_block(x, channels, kernel_size=7):
    """
    Single ConvNeXt block as described in paper:

    Input
      ↓
    Depthwise Conv (7x7) ← large kernel
      ↓
    Layer Normalization
      ↓
    Pointwise Conv (1x1) × 4 expansion
      ↓
    GELU activation
      ↓
    Pointwise Conv (1x1) compression
      ↓
    + Input (skip connection)
      ↓
    Output
    """
    residual = x

    # Step 1: Depthwise Conv 7x7
    # Captures spatial patterns with large kernel
    x = layers.DepthwiseConv2D(
        kernel_size=kernel_size,
        padding='same',
        use_bias=True
    )(x)

    # Step 2: Layer Normalization (not BatchNorm)
    # Paper uses LN as per equation (4,5,6)
    x = layers.LayerNormalization(
        epsilon=1e-6
    )(x)

    # Step 3: Pointwise Conv - expand channels x4
    # Inverted bottleneck: expand then compress
    x = layers.Dense(channels * 4)(x)

    # Step 4: GELU activation
    # Paper uses GELU (not ReLU)
    x = layers.Activation('gelu')(x)

    # Step 5: Pointwise Conv - compress back
    x = layers.Dense(channels)(x)

    # Step 6: Skip connection (residual)
    # If channels changed, project residual
    if residual.shape[-1] != channels:
        residual = layers.Dense(channels)(residual)

    x = layers.Add()([x, residual])

    return x

# ─────────────────────────────────────────────
# 5. DOWNSAMPLING BLOCK
#
# Paper: "Downsampling via 2x2 conv stride 2"
# Reduces: 56x56 → 28x28 → 14x14
# ─────────────────────────────────────────────
def downsample_block(x, out_channels):
    """
    Downsampling between stages.
    Uses LayerNorm + 2x2 Conv stride 2.
    """
    x = layers.LayerNormalization(
        epsilon=1e-6
    )(x)
    x = layers.Conv2D(
        out_channels,
        kernel_size=2,
        strides=2,
        padding='valid'
    )(x)
    return x

# ─────────────────────────────────────────────
# 6. BUILD FULL CONVNEXT MODEL
#
# Architecture from paper Fig. 3:
# Stage 1: 56x56x96  → 3 ConvNeXt blocks
# Stage 2: 28x28x192 → 3 ConvNeXt blocks
# Stage 3: 14x14x384 → 3 ConvNeXt blocks
# Global Avg Pool → LayerNorm → Dense → Softmax
# ─────────────────────────────────────────────
def build_convnext(input_shape=(224, 224, 3),
                   num_classes=4):
    """
    Custom ConvNeXt from paper:

    Input: 224×224×3
      ↓ Stem Conv 4x4 stride 4
    56×56×96
      ↓ 3× ConvNeXt blocks
    56×56×96
      ↓ Downsample (2x2 s2)
    28×28×192
      ↓ 3× ConvNeXt blocks
    28×28×192
      ↓ Downsample (2x2 s2)
    14×14×384
      ↓ 3× ConvNeXt blocks
    14×14×384
      ↓ Global Average Pool
    1×1×384
      ↓ LayerNorm + Dense(num_classes)
      ↓ Softmax
    """

    inputs = tf.keras.Input(shape=input_shape)

    # ── Stem ──
    # Patchify: 4x4 conv stride 4
    # 224x224 → 56x56
    x = layers.Conv2D(
        96,
        kernel_size=4,
        strides=4,
        padding='valid'
    )(inputs)
    x = layers.LayerNormalization(
        epsilon=1e-6
    )(x)

    print(f"After stem    : {x.shape}")

    # ── Stage 1: 56×56×96 ──
    # 3 ConvNeXt blocks, channels=96
    for i in range(3):
        x = convnext_block(x, channels=96)
    print(f"After stage 1 : {x.shape}")

    # ── Downsample 1: 56×56 → 28×28 ──
    x = downsample_block(x, out_channels=192)
    print(f"After down 1  : {x.shape}")

    # ── Stage 2: 28×28×192 ──
    # 3 ConvNeXt blocks, channels=192
    for i in range(3):
        x = convnext_block(x, channels=192)
    print(f"After stage 2 : {x.shape}")

    # ── Downsample 2: 28×28 → 14×14 ──
    x = downsample_block(x, out_channels=384)
    print(f"After down 2  : {x.shape}")

    # ── Stage 3: 14×14×384 ──
    # 3 ConvNeXt blocks, channels=384
    for i in range(3):
        x = convnext_block(x, channels=384)
    print(f"After stage 3 : {x.shape}")

    # ── Head ──
    # Global Average Pooling: 14×14×384 → 384
    x = layers.GlobalAveragePooling2D()(x)
    print(f"After GAP     : {x.shape}")

    # Layer Normalization
    x = layers.LayerNormalization(
        epsilon=1e-6
    )(x)

    # Stochastic depth / dropout
    # Paper uses dropout_rate=0.5
    x = layers.Dropout(0.5)(x)

    # Final classification layer
    outputs = layers.Dense(
        num_classes,
        activation='softmax'
    )(x)

    model = Model(
        inputs, outputs,
        name="Custom_ConvNeXt"
    )

    return model

# ─────────────────────────────────────────────
# 7. COMPILE AND TRAIN
#
# Hyperparameters from paper:
# LR = 1e-3
# Beta1=0.9, Beta2=0.999
# Batch=64 (we use 16 for CPU)
# Dropout=0.5
# L2=0.000014
# ─────────────────────────────────────────────
def compile_and_train(model, train_ds, test_ds,
                      epochs=50,
                      model_name="ConvNeXt"):

    # Paper hyperparameters
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3,
            beta_1=0.9,
            beta_2=0.999
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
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
            patience=6,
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

    print(f"\n{'='*55}")
    print(f"  Training Custom {model_name}")
    print(f"  LR=1e-3 | Beta1=0.9 | Beta2=0.999")
    print(f"  Train: {train_ds.samples} images")
    print(f"  Test : {test_ds.samples} images")
    print(f"{'='*55}\n")

    t0 = time.time()

    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    train_time = time.time() - t0
    best_acc = max(
        history.history['val_accuracy']
    ) * 100

    print(f"\nTraining done in {train_time:.1f}s")
    print(f"Best val accuracy: {best_acc:.2f}%")

    return history, train_time

# ─────────────────────────────────────────────
# 8. PLOT HISTORY
# ─────────────────────────────────────────────
def plot_history(history, model_name="ConvNeXt"):

    ep = range(1, len(
        history.history['accuracy']
    ) + 1)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))

    ax[0].plot(ep,
               history.history['accuracy'],
               color='steelblue',
               label='Train', lw=2)
    ax[0].plot(ep,
               history.history['val_accuracy'],
               color='orangered',
               label='Test', lw=2)
    ax[0].set_title(
        f"{model_name} — Accuracy",
        fontsize=12
    )
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Accuracy")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)
    ax[0].set_ylim([0, 1.05])

    ax[1].plot(ep,
               history.history['loss'],
               color='steelblue',
               label='Train', lw=2)
    ax[1].plot(ep,
               history.history['val_loss'],
               color='orangered',
               label='Test', lw=2)
    ax[1].set_title(
        f"{model_name} — Loss",
        fontsize=12
    )
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)

    plt.suptitle(
        f"Custom {model_name} Training History\n"
        f"(Based on IEEE Sensors Letters 2026)",
        fontsize=12, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(
        f"training_history_{model_name}.png",
        dpi=150
    )
    plt.show()
    print(f"Training history saved.")

# ─────────────────────────────────────────────
# 9. FULL EVALUATION
# ─────────────────────────────────────────────
def evaluate_model(model, test_ds,
                   model_name="ConvNeXt"):

    class_names = list(
        test_ds.class_indices.keys()
    )
    print(f"\nEvaluating {model_name}...")

    test_ds.reset()
    t0 = time.time()
    y_pred_probs = model.predict(
        test_ds, verbose=1
    )
    test_time = time.time() - t0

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

    # Classification Report
    report = classification_report(
        y_true, y_pred,
        target_names=class_names
    )
    print("\nClassification Report:")
    print("─"*55)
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

    # Per-Class Accuracy
    per_class_acc = (
        cm.diagonal() / cm.sum(axis=1) * 100
    )

    print("\nPer-Class Accuracy:")
    for cls, a in zip(class_names, per_class_acc):
        bar = "█" * int(a/5)
        print(f"  {cls:<4}: {a:>6.2f}%  {bar}")

    plt.figure(figsize=(7, 4))
    colors = ['steelblue','orangered',
              'seagreen','purple']
    bars = plt.bar(
        class_names, per_class_acc,
        color=colors, edgecolor='black',
        alpha=0.85
    )
    for bar, val in zip(bars, per_class_acc):
        plt.text(
            bar.get_x() + bar.get_width()/2,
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
        f"per_class_{model_name}.png",
        dpi=150
    )
    plt.show()

    test_ds.reset()
    test_loss, _ = model.evaluate(
        test_ds, verbose=0
    )

    return (accuracy, f1, test_time,
            test_loss, per_class_acc,
            class_names)

# ─────────────────────────────────────────────
# 10. MAIN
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
    print("\nStep 1: Loading data...")
    train_ds, test_ds = load_data(
        TRAIN_DIR, TEST_DIR,
        IMG_SIZE, BATCH_SIZE
    )
    CLASS_NAMES = list(
        train_ds.class_indices.keys()
    )
    print(f"Classes : {CLASS_NAMES}")
    print(f"Train   : {train_ds.samples}")
    print(f"Test    : {test_ds.samples}")

    # Build model
    print("\nStep 2: Building ConvNeXt...")
    model = build_convnext(
        input_shape=(224, 224, 3),
        num_classes=NUM_CLASSES
    )
    model.summary()

    # Count parameters
    total_params = model.count_params()
    print(f"\nTotal parameters: "
          f"{total_params:,} "
          f"({total_params/1e6:.2f}M)")
    print(f"Paper target    : ~5.1M")

    # Train
    print("\nStep 3: Training...")
    history, train_time = compile_and_train(
        model, train_ds, test_ds,
        epochs=50,
        model_name=MODEL_NAME
    )

    # Plot
    print("\nStep 4: Plotting...")
    plot_history(history, MODEL_NAME)

    # Evaluate
    print("\nStep 5: Evaluating...")
    (accuracy, f1, test_time,
     test_loss, per_class_acc,
     class_names) = evaluate_model(
        model, test_ds, MODEL_NAME
    )

    # Save results
    results = {
        "Model"          : [MODEL_NAME],
        "Accuracy (%)"   : [round(accuracy,    2)],
        "F1 Score (%)"   : [round(f1,          2)],
        "Test Loss"      : [round(test_loss,    4)],
        "Train Time (s)" : [round(train_time,   2)],
        "Test Time (s)"  : [round(test_time,    2)],
        "Parameters (M)" : [round(
            model.count_params()/1e6, 2
        )],
    }
    for cls, a in zip(class_names, per_class_acc):
        results[f"Acc_{cls}(%)"] = [round(a, 2)]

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
    print(f"  per_class_{MODEL_NAME}.png")
    print(f"  training_history_{MODEL_NAME}.png")
    print(f"  classification_report_{MODEL_NAME}.txt")
    print(f"  results_{MODEL_NAME}.csv")
    print(f"  {MODEL_NAME}_best.keras")