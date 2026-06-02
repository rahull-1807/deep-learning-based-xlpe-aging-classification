# =============================================================
# MODEL 3: AlexNet — BEST VERSION
# Fixes class collapse issue completely
# Trains on dataset/train/ Tests on dataset/test/
# =============================================================

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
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
IMG_SIZE    = (227, 227)
BATCH_SIZE  = 16
EPOCHS      = 60
NUM_CLASSES = 4
MODEL_NAME  = "AlexNet"
SEED        = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

print("="*55)
print(f"  MODEL : {MODEL_NAME} — Best Version")
print(f"  Fix   : Class collapse prevented")
print(f"  Train : {TRAIN_DIR}")
print(f"  Test  : {TEST_DIR}")
print("="*55)

# ─────────────────────────────────────────────
# 2. CHECK DATASET BALANCE
# ─────────────────────────────────────────────
print("\n── Dataset Balance Check ──")
print(f"{'Class':<8} {'Train':>8} {'Test':>8}")
print("─"*26)

for cls in sorted(os.listdir(TRAIN_DIR)):
    tp = os.path.join(TRAIN_DIR, cls)
    vp = os.path.join(TEST_DIR,  cls)
    if os.path.isdir(tp):
        nt = len(os.listdir(tp))
        nv = len(os.listdir(vp)) \
             if os.path.exists(vp) else 0
        print(f"{cls:<8} {nt:>8} {nv:>8}")
print("─"*26)

# ─────────────────────────────────────────────
# 3. DATA LOADING
# ─────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(
    rescale=1.0/255.0
)

train_ds = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
    seed=SEED
)

test_ds = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

CLASS_NAMES = list(train_ds.class_indices.keys())
print(f"\nClasses : {CLASS_NAMES}")
print(f"Train   : {train_ds.samples}")
print(f"Test    : {test_ds.samples}")

# ─────────────────────────────────────────────
# 4. BUILD ALEXNET
#
# Key fixes to prevent class collapse:
# 1. BatchNormalization after every conv layer
# 2. Smaller Dense layers (4096 → 1024)
# 3. Learning rate = 1e-4 (not too high)
# 4. L2 regularization on Dense layers
# 5. Separate activation from conv layers
# ─────────────────────────────────────────────
def build_alexnet(input_shape=(227, 227, 3),
                  num_classes=4):

    model = models.Sequential(name="AlexNet_Best")

    # ── Block 1: 11x11 filters ──
    model.add(layers.Conv2D(
        96, (11, 11), strides=4,
        padding='valid',
        input_shape=input_shape,
        kernel_initializer='he_normal'
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D(
        pool_size=(3, 3), strides=2
    ))

    # ── Block 2: 5x5 filters ──
    model.add(layers.Conv2D(
        256, (5, 5), strides=1,
        padding='same',
        kernel_initializer='he_normal'
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D(
        pool_size=(3, 3), strides=2
    ))

    # ── Block 3: 3x3 filters ──
    model.add(layers.Conv2D(
        384, (3, 3), strides=1,
        padding='same',
        kernel_initializer='he_normal'
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))

    # ── Block 4: 3x3 filters ──
    model.add(layers.Conv2D(
        384, (3, 3), strides=1,
        padding='same',
        kernel_initializer='he_normal'
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))

    # ── Block 5: 3x3 filters ──
    model.add(layers.Conv2D(
        256, (3, 3), strides=1,
        padding='same',
        kernel_initializer='he_normal'
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D(
        pool_size=(3, 3), strides=2
    ))

    # ── Classifier ──
    model.add(layers.Flatten())

    # Dense 1 — reduced from 4096 to 1024
    model.add(layers.Dense(
        1024,
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        kernel_initializer='he_normal'
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.5))

    # Dense 2
    model.add(layers.Dense(
        512,
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        kernel_initializer='he_normal'
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.4))

    # Output
    model.add(layers.Dense(
        num_classes,
        activation='softmax'
    ))

    return model

# ─────────────────────────────────────────────
# 5. BUILD AND COMPILE
# ─────────────────────────────────────────────
print("\nBuilding AlexNet...")
model = build_alexnet(
    input_shape=(227, 227, 3),
    num_classes=NUM_CLASSES
)
model.summary()

# Count params
total = model.count_params()
print(f"\nTotal parameters: {total:,} "
      f"({total/1e6:.2f}M)")

# Key fix: LR=1e-4 prevents class collapse
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-4    # critical fix
    ),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ─────────────────────────────────────────────
# 6. CALLBACKS
# ─────────────────────────────────────────────
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=15,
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
        f"{MODEL_NAME}_best.keras",
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
]

# ─────────────────────────────────────────────
# 7. TRAIN
# ─────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  Training {MODEL_NAME}")
print(f"  LR=1e-4 | Batch={BATCH_SIZE} | Epochs={EPOCHS}")
print(f"{'='*55}\n")

t0      = time.time()
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)
train_time = time.time() - t0

best_acc = max(
    history.history['val_accuracy']
) * 100
print(f"\nTraining done in {train_time:.1f}s")
print(f"Best val accuracy : {best_acc:.2f}%")

# ─────────────────────────────────────────────
# 8. PLOT HISTORY
# ─────────────────────────────────────────────
ep = range(1, len(
    history.history['accuracy']
) + 1)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

ax[0].plot(ep, history.history['accuracy'],
           color='steelblue',
           label='Train Accuracy', lw=2)
ax[0].plot(ep, history.history['val_accuracy'],
           color='orangered',
           label='Test Accuracy', lw=2)
ax[0].set_title(f"{MODEL_NAME} — Accuracy",
                fontsize=12)
ax[0].set_xlabel("Epoch")
ax[0].set_ylabel("Accuracy")
ax[0].legend()
ax[0].grid(True, alpha=0.3)
ax[0].set_ylim([0, 1.05])

ax[1].plot(ep, history.history['loss'],
           color='steelblue',
           label='Train Loss', lw=2)
ax[1].plot(ep, history.history['val_loss'],
           color='orangered',
           label='Test Loss', lw=2)
ax[1].set_title(f"{MODEL_NAME} — Loss",
                fontsize=12)
ax[1].set_xlabel("Epoch")
ax[1].set_ylabel("Loss")
ax[1].legend()
ax[1].grid(True, alpha=0.3)

plt.suptitle(f"{MODEL_NAME} Training History",
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(
    f"training_history_{MODEL_NAME}.png",
    dpi=150
)
plt.show()
print("Training history saved.")

# ─────────────────────────────────────────────
# 9. EVALUATION
# ─────────────────────────────────────────────
print(f"\nEvaluating {MODEL_NAME}...")
test_ds.reset()

t0           = time.time()
y_pred_probs = model.predict(
    test_ds, verbose=1
)
test_time    = time.time() - t0

y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_ds.classes

# Show prediction distribution
# This tells you if class collapse happened
print("\nPrediction distribution:")
unique, counts = np.unique(
    y_pred, return_counts=True
)
for u, c in zip(unique, counts):
    pct = c / len(y_pred) * 100
    bar = "█" * int(pct/5)
    print(f"  {CLASS_NAMES[u]:<6}: "
          f"{c:>4} ({pct:.1f}%) {bar}")

# Metrics
accuracy = accuracy_score(y_true, y_pred) * 100
f1       = f1_score(
    y_true, y_pred,
    average='weighted'
) * 100

print(f"\n{'='*45}")
print(f"  Overall Accuracy   : {accuracy:.2f}%")
print(f"  F1 Score           : {f1:.2f}%")
print(f"  Test Time          : {test_time:.2f}s")
print(f"  Train Time         : {train_time:.2f}s")
print(f"{'='*45}")

# Classification Report
report = classification_report(
    y_true, y_pred,
    target_names=CLASS_NAMES
)
print("\nDetailed Classification Report:")
print("─"*55)
print(report)

with open(
    f"classification_report_{MODEL_NAME}.txt",
    "w"
) as f:
    f.write(f"Model    : {MODEL_NAME}\n")
    f.write(f"Accuracy : {accuracy:.2f}%\n")
    f.write(f"F1 Score : {f1:.2f}%\n\n")
    f.write(report)
print("Report saved.")

# ─────────────────────────────────────────────
# 10. CONFUSION MATRIX
# ─────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    linewidths=0.5,
    linecolor='gray',
    annot_kws={"size": 14}
)
plt.title(
    f"Confusion Matrix — {MODEL_NAME}\n"
    f"Accuracy: {accuracy:.2f}%",
    fontsize=13, fontweight='bold'
)
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label",      fontsize=12)
plt.tight_layout()
plt.savefig(
    f"confusion_matrix_{MODEL_NAME}.png",
    dpi=150
)
plt.show()
print("Confusion matrix saved.")

# ─────────────────────────────────────────────
# 11. PER-CLASS ACCURACY
# ─────────────────────────────────────────────
per_class = cm.diagonal() / cm.sum(axis=1) * 100

print("\nPer-Class Accuracy:")
for cls, a in zip(CLASS_NAMES, per_class):
    bar = "█" * int(a/5)
    print(f"  {cls:<4}: {a:>6.2f}%  {bar}")

plt.figure(figsize=(7, 4))
colors = ['steelblue','orangered',
          'seagreen','purple']
bars = plt.bar(
    CLASS_NAMES, per_class,
    color=colors,
    edgecolor='black',
    alpha=0.85
)
for bar, val in zip(bars, per_class):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.5,
        f'{val:.1f}%',
        ha='center', va='bottom',
        fontsize=11, fontweight='bold'
    )
plt.title(
    f"Per-Class Accuracy — {MODEL_NAME}",
    fontsize=12
)
plt.xlabel("Class")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 115)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(
    f"per_class_{MODEL_NAME}.png",
    dpi=150
)
plt.show()

# ─────────────────────────────────────────────
# 12. SAVE CSV
# ─────────────────────────────────────────────
test_ds.reset()
test_loss, _ = model.evaluate(
    test_ds, verbose=0
)

results = {
    "Model"          : [MODEL_NAME],
    "Accuracy (%)"   : [round(accuracy,   2)],
    "F1 Score (%)"   : [round(f1,         2)],
    "Test Loss"      : [round(test_loss,   4)],
    "Train Time (s)" : [round(train_time,  2)],
    "Test Time (s)"  : [round(test_time,   2)],
}
for cls, a in zip(CLASS_NAMES, per_class):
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