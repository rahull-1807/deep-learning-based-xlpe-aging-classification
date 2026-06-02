import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import time
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# 1. Configuration
TEST_DIR = "dataset/test" 
MODEL_PATH = "AlexNet_best.keras"
IMG_SIZE = (227, 227)
BATCH_SIZE = 30
MODEL_NAME = "AlexNet"

# 2. Load Model
model = tf.keras.models.load_model(MODEL_PATH)

# 3. Load Test Data
datagen = ImageDataGenerator(rescale=1.0 / 255.0)

test_ds = datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    seed=42,
    shuffle=False
)

class_names = list(test_ds.class_indices.keys())

# 4. Get Predictions
test_start = time.time()
y_pred_probs = model.predict(test_ds, verbose=1)
test_time = time.time() - test_start

y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_ds.classes

# 5. Accuracy & F1
accuracy = accuracy_score(y_true, y_pred) * 100
f1 = f1_score(y_true, y_pred, average='weighted') * 100

# 6. Classification Report
report = classification_report(y_true, y_pred, target_names=class_names)
with open(f"classification_report_{MODEL_NAME}.txt", "w") as f:
    f.write(report)

# 7. Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title(f"Confusion Matrix — {MODEL_NAME}")
plt.tight_layout()
plt.savefig(f"confusion_matrix_{MODEL_NAME}.png", dpi=150)
plt.close()

# 8. Per-Class Accuracy
per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
plt.figure(figsize=(7, 4))
bars = plt.bar(class_names, per_class_acc, color=['steelblue','orangered','seagreen','purple'], edgecolor='black')
for bar, val in zip(bars, per_class_acc):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}%', ha='center', va='bottom')
plt.title(f"Per-Class Accuracy — {MODEL_NAME}")
plt.ylim(0, 115)
plt.tight_layout()
plt.savefig(f"per_class_accuracy_{MODEL_NAME}.png", dpi=150)
plt.close()

# 9. Evaluate Loss
test_loss, test_acc = model.evaluate(test_ds, verbose=0)

# 10. Save Results
results = {
    "Model": [MODEL_NAME],
    "Accuracy (%)": [round(accuracy, 2)],
    "F1 Score (%)": [round(f1, 2)],
    "Test Loss": [round(test_loss, 4)],
    "Test Time (s)": [round(test_time, 2)],
}

for cls, acc_val in zip(class_names, per_class_acc):
    results[f"Acc_{cls} (%)"] = [round(acc_val, 2)]

pd.DataFrame(results).to_csv(f"full_results_{MODEL_NAME}.csv", index=False)
print("Testing complete. All evaluation files saved.")