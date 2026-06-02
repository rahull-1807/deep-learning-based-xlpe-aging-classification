import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

TEST_DIR    = "dataset/test"
MODEL_PATH  = "ConvNeXt_best.keras"
MODEL_NAME  = "ConvNeXt"
IMG_SIZE    = (224, 224)
CLASS_NAMES = ['h', 'l', 'm', 'vl']
COLORS      = ['#FF6B6B','#4ECDC4','#45B7D1','#96CEB4']
MARKERS     = ['o', 's', '^', 'D']
SEED        = 42

print(f"Loading {MODEL_NAME}...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Loaded!")

# layer_normalization_12 = shape (None, 384)
extractor = Model(
    inputs=model.input,
    outputs=model.get_layer(
        "layer_normalization_12"
    ).output
)
print(f"Extractor output: {extractor.output.shape}")

test_ds = ImageDataGenerator(
    rescale=1.0/255.0
).flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=16,
    class_mode="categorical",
    shuffle=False
)

print("Extracting features...")
test_ds.reset()
all_features = []
all_labels   = []

for i, (images, labels) in enumerate(test_ds):
    feats = extractor.predict(images, verbose=0)
    all_features.append(feats)
    all_labels.append(np.argmax(labels, axis=1))
    print(f"  Batch {i+1}/{len(test_ds)}", end='\r')
    if (i+1) >= len(test_ds):
        break

features = np.concatenate(all_features, axis=0)
labels   = np.concatenate(all_labels,   axis=0)
print(f"\nFeatures: {features.shape}")

features = StandardScaler().fit_transform(features)

if features.shape[1] > 50:
    features = PCA(
        n_components=50, random_state=SEED
    ).fit_transform(features)

print("Running t-SNE...")
tsne = TSNE(
    n_components=2,
    perplexity=30,
    max_iter=1000,
    learning_rate='auto',
    init='pca',
    random_state=SEED
)
f2d = tsne.fit_transform(features)
print("t-SNE done!")

fig, ax = plt.subplots(figsize=(8, 6))
for idx, cls in enumerate(CLASS_NAMES):
    mask = labels == idx
    ax.scatter(
        f2d[mask, 0], f2d[mask, 1],
        c=COLORS[idx], marker=MARKERS[idx],
        label=cls, alpha=0.8, s=80,
        edgecolors='white', linewidths=0.5
    )
ax.set_title(f"t-SNE — {MODEL_NAME}",
             fontsize=14, fontweight='bold')
ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.legend(title="Class", fontsize=11)
ax.grid(True, alpha=0.25, linestyle='--')
ax.set_facecolor('#f8f9fa')
plt.tight_layout()
plt.savefig(f"tsne_{MODEL_NAME}.png",
            dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved: tsne_{MODEL_NAME}.png")