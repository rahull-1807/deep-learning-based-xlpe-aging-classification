# =============================================================
# EVALUATE ResNet50 — Extract ALL Results
# Run this after model4_resnet50.py finishes
# =============================================================

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (classification_report,
                             confusion_matrix,
                             accuracy_score,
                             f1_score)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
TEST_DIR    = "dataset/test"
MODEL_PATH  = "ResNet50_best.keras"
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 16
MODEL_NAME  = "ResNet50"

# ─────────────────────────────────────────────
# 1. LOAD MODEL
# ─────────────────────────────────────────────
print("="*55)
print(f"  Loading {MODEL_NAME}...")
print("="*55)

model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")
model.summary()

# ─────────────────────────────────────────────
# 2. LOAD TEST DATA
# ─────────────────────────────────────────────
test_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
)

test_ds = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False          # CRITICAL: keep False
)

class_names = list(test_ds.class_indices.keys())
print(f"\nClasses         : {class_names}")
print(f"Class mapping   : {test_ds.class_indices}")
print(f"Test samples    : {test_ds.samples}")

# ─────────────────────────────────────────────
# 3. GET PREDICTIONS
# ─────────────────────────────────────────────
print("\nRunning predictions...")

test_start   = time.time()
y_pred_probs = model.predict(test_ds, verbose=1)
test_time    = time.time() - test_start

y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_ds.classes

print(f"Predictions done in {test_time:.2f} seconds")

# Check prediction distribution
print("\nPrediction distribution:")
unique, counts = np.unique(y_pred, return_counts=True)
for u, c in zip(unique, counts):
    pct = c / len(y_pred) * 100
    print(f"  {class_names[u]:<6}: "
          f"{c:>4} predictions ({pct:.1f}%)")

# ─────────────────────────────────────────────
# 4. METRICS
# ─────────────────────────────────────────────
accuracy = accuracy_score(y_true, y_pred) * 100
f1       = f1_score(
    y_true, y_pred, average='weighted'
) * 100

print(f"\n{'='*45}")
print(f"  Overall Accuracy    : {accuracy:.2f}%")
print(f"  F1 Score (weighted) : {f1:.2f}%")
print(f"  Test Time           : {test_time:.2f}s")
print(f"{'='*45}")

# ─────────────────────────────────────────────
# 5. CLASSIFICATION REPORT
# ─────────────────────────────────────────────
print("\nDetailed Classification Report:")
print("─" * 55)
report = classification_report(
    y_true, y_pred,
    target_names=class_names
)
print(report)

with open(
    f"classification_report_{MODEL_NAME}.txt", "w"
) as f:
    f.write(f"Model    : {MODEL_NAME}\n")
    f.write(f"Accuracy : {accuracy:.2f}%\n")
    f.write(f"F1 Score : {f1:.2f}%\n\n")
    f.write(report)
print("Classification report saved.")

# ─────────────────────────────────────────────
# 6. CONFUSION MATRIX
# ─────────────────────────────────────────────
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
    f"Confusion Matrix — {MODEL_NAME}\n"
    f"Accuracy: {accuracy:.2f}%",
    fontsize=13, fontweight='bold'
)
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label",      fontsize=12)
plt.tight_layout()
plt.savefig(
    f"confusion_matrix_{MODEL_NAME}.png", dpi=150
)
plt.show()
print("Confusion matrix saved.")

# ─────────────────────────────────────────────
# 7. PER CLASS ACCURACY BAR CHART
# ─────────────────────────────────────────────
per_class_acc = (
    cm.diagonal() / cm.sum(axis=1) * 100
)

print("\nPer-Class Accuracy:")
for cls, acc in zip(class_names, per_class_acc):
    print(f"  {cls:<6}: {acc:.2f}%")

plt.figure(figsize=(7, 4))
colors = ['steelblue','orangered','seagreen','purple']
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
    f"Per-Class Accuracy — {MODEL_NAME}",
    fontsize=12
)
plt.xlabel("Class",        fontsize=11)
plt.ylabel("Accuracy (%)", fontsize=11)
plt.ylim(0, 115)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(
    f"per_class_accuracy_{MODEL_NAME}.png", dpi=150
)
plt.show()
print("Per-class chart saved.")

# ─────────────────────────────────────────────
# 8. VALIDATION LOSS
# ─────────────────────────────────────────────
print("\nCalculating test loss...")
test_loss, test_acc = model.evaluate(
    test_ds, verbose=1
)
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_acc*100:.2f}%")

# ─────────────────────────────────────────────
# 9. SAVE ALL TO CSV
# ─────────────────────────────────────────────
results = {
    "Model"          : [MODEL_NAME],
    "Accuracy (%)"   : [round(accuracy,  2)],
    "F1 Score (%)"   : [round(f1,        2)],
    "Test Loss"      : [round(test_loss,  4)],
    "Test Time (s)"  : [round(test_time,  2)],
}
for cls, acc_val in zip(class_names, per_class_acc):
    results[f"Acc_{cls} (%)"] = [round(acc_val, 2)]

df = pd.DataFrame(results)
df.to_csv(
    f"full_results_{MODEL_NAME}.csv", index=False
)

print(f"\n{'='*55}")
print("  ALL RESULTS SUMMARY")
print(f"{'='*55}")
print(df.to_string(index=False))

print(f"\nAll files saved:")
print(f"  confusion_matrix_{MODEL_NAME}.png")
print(f"  per_class_accuracy_{MODEL_NAME}.png")
print(f"  classification_report_{MODEL_NAME}.txt")
print(f"  full_results_{MODEL_NAME}.csv")