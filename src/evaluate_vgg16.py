# =============================================================
# MODEL EVALUATION SCRIPT: VGG16
# Run this to get stats on a previously trained model
# =============================================================

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# --- 1. CONFIGURATION ---
# IMPORTANT: This must be a folder of UNSEEN images for accurate testing
DATASET_DIR  = "dataset/test" 
MODEL_PATH   = "VGG16_best.keras" # Path to your trained model
MODEL_NAME   = "VGG16"
IMG_SIZE     = (224, 224)
BATCH_SIZE   = 32

print(f"--- Starting Evaluation for {MODEL_NAME} ---")

# --- 2. LOAD THE SAVED MODEL ---
print("Loading saved model...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# --- 3. LOAD TESTING DATA ---
# We do not use validation_split here because we assume this is a dedicated test folder
datagen = ImageDataGenerator(rescale=1.0 / 255.0)

print("\nLoading test dataset...")
test_ds = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False, # CRITICAL: Must be False so predictions align with true labels
    seed=42
)

class_names = list(test_ds.class_indices.keys())
print(f"Classes found: {class_names}")
print(f"Total test samples: {test_ds.samples}")

# --- 4. RUN PREDICTIONS ---
print("\nRunning predictions (this may take a moment)...")
start_time = time.time()

# Get the raw probability scores
y_pred_probs = model.predict(test_ds, verbose=1)

# Convert probabilities to actual class predictions (0, 1, 2, 3)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_ds.classes # The actual ground-truth labels

test_time = time.time() - start_time
print(f"Predictions completed in {test_time:.2f} seconds.")

# --- 5. CALCULATE METRICS ---
accuracy = accuracy_score(y_true, y_pred) * 100
f1 = f1_score(y_true, y_pred, average='weighted') * 100

print(f"\n{'='*40}")
print(f" {MODEL_NAME} OVERALL RESULTS")
print(f"{'='*40}")
print(f" Accuracy       : {accuracy:.2f}%")
print(f" F1 Score       : {f1:.2f}%")
print(f" Inference Time : {test_time:.2f} s")
print(f"{'='*40}")

# Generate detailed classification report
print("\nDetailed Classification Report:")
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

# Save text report
with open(f"classification_report_{MODEL_NAME}.txt", "w") as f:
    f.write(f"Model: {MODEL_NAME}\n")
    f.write(f"Overall Accuracy: {accuracy:.2f}%\n")
    f.write(f"Weighted F1 Score: {f1:.2f}%\n\n")
    f.write(report)

# --- 6. CONFUSION MATRIX ---
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names,
            linewidths=0.5, linecolor='gray')

plt.title(f"Confusion Matrix: {MODEL_NAME}\nAccuracy: {accuracy:.2f}%", fontsize=14, fontweight='bold')
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.tight_layout()
plt.savefig(f"confusion_matrix_{MODEL_NAME}.png", dpi=150)
plt.show()

# --- 7. PER-CLASS ACCURACY CHART ---
# Diagonal of confusion matrix = correct predictions per class
per_class_acc = (cm.diagonal() / cm.sum(axis=1)) * 100

plt.figure(figsize=(8, 5))
bars = plt.bar(class_names, per_class_acc, color=["#0062FF", "#FF5E00", "#00FF3C", '#C44E52'], edgecolor='black')

# Add percentage text on top of bars
for bar, acc_val in zip(bars, per_class_acc):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{acc_val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.title(f"Per-Class Accuracy: {MODEL_NAME}", fontsize=14)
plt.xlabel("Cable Condition Class", fontsize=12)
plt.ylabel("Accuracy (%)", fontsize=12)
plt.ylim(0, 110) # Give space for the text labels
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(f"per_class_accuracy_{MODEL_NAME}.png", dpi=150)
plt.show()

# --- 8. SAVE SUMMARY TO CSV ---
# This is highly useful for your comparative study later
results_dict = {
    "Model": [MODEL_NAME],
    "Overall Accuracy (%)": [round(accuracy, 2)],
    "F1 Score (%)": [round(f1, 2)],
    "Testing Time (s)": [round(test_time, 2)]
}

# Add individual class accuracies to the CSV
for cls, acc_val in zip(class_names, per_class_acc):
    results_dict[f"Accuracy_{cls} (%)"] = [round(acc_val, 2)]

df_results = pd.DataFrame(results_dict)
df_results.to_csv(f"summary_results_{MODEL_NAME}.csv", index=False)

print(f"\nAll charts and reports successfully saved for {MODEL_NAME}!")