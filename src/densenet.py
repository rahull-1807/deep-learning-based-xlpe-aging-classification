import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet201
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
MODEL_NAME  = "DenseNet201"
SEED        = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

print("="*55)
print(f"  MODEL : {MODEL_NAME}")
print(f"  Train : {TRAIN_DIR}")
print(f"  Test  : {TEST_DIR}")
print("="*55)

# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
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
# BUILD MODEL
# ─────────────────────────────────────────────
base = DenseNet201(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)
base.trainable = False

print(f"\nDenseNet201: {len(base.layers)} layers")

inputs = tf.keras.Input(shape=(224, 224, 3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)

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
    NUM_CLASSES, activation='softmax'
)(x)

model = Model(inputs, outputs,
              name="DenseNet201")
model.summary()

# ─────────────────────────────────────────────
# PHASE 1 — HEAD TRAINING
# ─────────────────────────────────────────────
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

cb1 = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        mode='max', verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3, patience=5,
        min_lr=1e-7, verbose=1
    ),
    ModelCheckpoint(
        f"{MODEL_NAME}_phase1.keras",
        monitor='val_accuracy',
        save_best_only=True,
        mode='max', verbose=0
    )
]

print("\n" + "="*55)
print("  PHASE 1 — Head Training (LR=1e-3)")
print("="*55)

t0 = time.time()
h1 = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=30,
    callbacks=cb1,
    verbose=1
)
t1 = time.time() - t0
print(f"\nPhase 1 done: {t1:.1f}s")
print(f"Best val acc: "
      f"{max(h1.history['val_accuracy'])*100:.2f}%")

# ─────────────────────────────────────────────
# PHASE 2 — FINE TUNING
# ─────────────────────────────────────────────
base.trainable = True
freeze_at = len(base.layers) - 50

for layer in base.layers[:freeze_at]:
    layer.trainable = False

for layer in base.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

cb2 = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        mode='max', verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3, patience=5,
        min_lr=1e-9, verbose=1
    ),
    ModelCheckpoint(
        f"{MODEL_NAME}_best.keras",
        monitor='val_accuracy',
        save_best_only=True,
        mode='max', verbose=1
    )
]

print("\n" + "="*55)
print("  PHASE 2 — Fine Tuning (LR=1e-5)")
print("="*55)

t2 = time.time()
h2 = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=30,
    callbacks=cb2,
    verbose=1
)
t2 = time.time() - t2
total_time = t1 + t2

print(f"\nPhase 2 done    : {t2:.1f}s")
print(f"Total train time : {total_time:.1f}s")

# ─────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────
acc      = h1.history['accuracy']     + h2.history['accuracy']
val_acc  = h1.history['val_accuracy'] + h2.history['val_accuracy']
loss     = h1.history['loss']         + h2.history['loss']
val_loss = h1.history['val_loss']     + h2.history['val_loss']
p1       = len(h1.history['accuracy'])

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

ax[0].plot(acc,     color='steelblue',
           label='Train', lw=2)
ax[0].plot(val_acc, color='orangered',
           label='Test',  lw=2)
ax[0].axvline(p1, color='green',
              linestyle='--',
              label=f'Fine-tune ep{p1}')
ax[0].set_title(f"{MODEL_NAME} — Accuracy")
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
              label=f'Fine-tune ep{p1}')
ax[1].set_title(f"{MODEL_NAME} — Loss")
ax[1].set_xlabel("Epoch")
ax[1].set_ylabel("Loss")
ax[1].legend()
ax[1].grid(True, alpha=0.3)

plt.suptitle(f"{MODEL_NAME} Training History",
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f"training_history_{MODEL_NAME}.png",
            dpi=150)
plt.show()

# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────
print(f"\nEvaluating {MODEL_NAME}...")
test_ds.reset()

t0 = time.time()
y_pred_probs = model.predict(test_ds, verbose=1)
test_time    = time.time() - t0

y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_ds.classes

accuracy = accuracy_score(y_true, y_pred) * 100
f1       = f1_score(y_true, y_pred,
                    average='weighted') * 100

print(f"\n{'='*45}")
print(f"  Accuracy   : {accuracy:.2f}%")
print(f"  F1 Score   : {f1:.2f}%")
print(f"  Test Time  : {test_time:.2f}s")
print(f"  Train Time : {total_time:.2f}s")
print(f"{'='*45}")

report = classification_report(
    y_true, y_pred, target_names=CLASS_NAMES
)
print("\nClassification Report:")
print(report)

with open(
    f"classification_report_{MODEL_NAME}.txt", "w"
) as f:
    f.write(f"Accuracy: {accuracy:.2f}%\n")
    f.write(f"F1 Score: {f1:.2f}%\n\n")
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d',
            cmap='Blues',
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            linewidths=0.5,
            annot_kws={"size": 14})
plt.title(
    f"Confusion Matrix — {MODEL_NAME}\n"
    f"Accuracy: {accuracy:.2f}%",
    fontsize=13, fontweight='bold'
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(
    f"confusion_matrix_{MODEL_NAME}.png", dpi=150
)
plt.show()

# Per class accuracy
per_class = cm.diagonal() / cm.sum(axis=1) * 100

plt.figure(figsize=(7, 4))
bars = plt.bar(
    CLASS_NAMES, per_class,
    color=['steelblue','orangered',
           'seagreen','purple'],
    edgecolor='black', alpha=0.85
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
    f"Per-Class Accuracy — {MODEL_NAME}"
)
plt.ylim(0, 115)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(
    f"per_class_{MODEL_NAME}.png", dpi=150
)
plt.show()

# Save CSV
test_loss, _ = model.evaluate(test_ds, verbose=0)
results = {
    "Model"          : [MODEL_NAME],
    "Accuracy (%)"   : [round(accuracy,    2)],
    "F1 Score (%)"   : [round(f1,          2)],
    "Test Loss"      : [round(test_loss,    4)],
    "Train Time (s)" : [round(total_time,   2)],
    "Test Time (s)"  : [round(test_time,    2)],
}
for cls, a in zip(CLASS_NAMES, per_class):
    results[f"Acc_{cls}(%)"] = [round(a, 2)]

df = pd.DataFrame(results)
df.to_csv(
    f"results_{MODEL_NAME}.csv", index=False
)
print(f"\nAll files saved!")
print(df.to_string(index=False))