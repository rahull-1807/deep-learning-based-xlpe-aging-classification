# =============================================================
# t-SNE FIXED VERSION — All 6 Models
# Fixes: Sequential model input + n_iter → max_iter
# =============================================================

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

print("="*55)
print("  t-SNE Feature Visualization — Fixed")
print(f"  TensorFlow : {tf.__version__}")
import sklearn
print(f"  Scikit-learn: {sklearn.__version__}")
print("="*55)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
TEST_DIR    = "dataset/test"
CLASS_NAMES = ['h', 'l', 'm', 'vl']
SEED        = 42
COLORS      = ['#FF6B6B','#4ECDC4',
               '#45B7D1','#96CEB4']
MARKERS     = ['o', 's', '^', 'D']

# ── Model configs ──
# feature_layer = layer to extract from
# Use layer names printed in previous run
MODELS_CONFIG = {
    "CustomCNN": {
        "path"         : "CustomCNN_best.keras",
        "img_size"     : (224, 224),
        "is_sequential": True,     # ← Sequential model
        "feature_layer": "dense"   # second-to-last
    },
    "VGG16": {
        "path"         : "VGG16_best.keras",
        "img_size"     : (224, 224),
        "is_sequential": False,
        "feature_layer": "dense_1" # shape (None,256)
    },
    "AlexNet": {
        "path"         : "AlexNet_best.keras",
        "img_size"     : (227, 227),
        "is_sequential": True,     # ← Sequential model
        "feature_layer": "dense_1" # shape (None,512)
    },
    "ResNet50": {
        "path"         : "ResNet50_best.keras",
        "img_size"     : (224, 224),
        "is_sequential": False,
        "feature_layer": "dense_2" # shape (None,256)
    },
    "DenseNet201": {
        "path"         : "DenseNet201_best.keras",
        "img_size"     : (224, 224),
        "is_sequential": False,
        "feature_layer": "dense_2" # shape (None,256)
    },
    "ConvNeXt": {
        "path"         : "ConvNeXt_best.keras",
        "img_size"     : (224, 224),
        "is_sequential": False,
        "feature_layer": "layer_normalization_12"
    },
}

# ─────────────────────────────────────────────
# CHECK FILES
# ─────────────────────────────────────────────
print("\nChecking model files...")
print("─"*45)
available = {}
for name, cfg in MODELS_CONFIG.items():
    exists = os.path.exists(cfg["path"])
    status = "✅ Found" if exists else "❌ Missing"
    print(f"  {name:<15}: {status}")
    if exists:
        available[name] = cfg
print("─"*45)
print(f"  {len(available)} models ready\n")

# ─────────────────────────────────────────────
# FIX 1: EXTRACT FEATURES
# Handles both Sequential and Functional models
# ─────────────────────────────────────────────
def extract_features(model, cfg,
                     model_name):
    """
    Extracts features handling both
    Sequential and Functional API models.
    """
    img_size      = cfg["img_size"]
    is_sequential = cfg["is_sequential"]
    feature_layer = cfg["feature_layer"]

    # Load test data
    test_ds = ImageDataGenerator(
        rescale=1.0/255.0
    ).flow_from_directory(
        TEST_DIR,
        target_size=img_size,
        batch_size=16,
        class_mode="categorical",
        shuffle=False
    )

    print(f"\n  Feature layer : '{feature_layer}'")
    print(f"  Test images   : {test_ds.samples}")
    print(f"  Model type    : "
          f"{'Sequential' if is_sequential else 'Functional'}")

    test_ds.reset()
    all_features = []
    all_labels   = []
    total        = len(test_ds)

    for i, (images, labels) in enumerate(test_ds):

        if is_sequential:
            # ── FIX FOR SEQUENTIAL MODELS ──
            # Run batch through model layer by layer
            # until we reach the feature layer
            x = images
            found = False
            for layer in model.layers:
                x = layer(x, training=False)
                if layer.name == feature_layer:
                    found = True
                    break

            if not found:
                # Fallback: use second-to-last output
                x = images
                for layer in model.layers[:-1]:
                    x = layer(x, training=False)

            feats = x.numpy()

        else:
            # ── FUNCTIONAL MODELS ──
            # Standard feature extractor
            if i == 0:
                # Build extractor only once
                extractor = Model(
                    inputs=model.input,
                    outputs=model.get_layer(
                        feature_layer
                    ).output
                )
            feats = extractor.predict(
                images, verbose=0
            )

        # Flatten if spatial features (4D)
        if len(feats.shape) > 2:
            feats = feats.reshape(
                feats.shape[0], -1
            )

        all_features.append(feats)
        all_labels.append(
            np.argmax(labels, axis=1)
        )

        print(f"  Batch {i+1}/{total}",
              end='\r')

        if (i+1) >= total:
            break

    print(f"\n  Batches done!")

    features = np.concatenate(
        all_features, axis=0
    )
    labels_arr = np.concatenate(
        all_labels, axis=0
    )

    print(f"  Features shape: {features.shape}")
    print(f"  Labels shape  : {labels_arr.shape}")

    return features, labels_arr

# ─────────────────────────────────────────────
# FIX 2: t-SNE
# Changed n_iter → max_iter for new sklearn
# ─────────────────────────────────────────────
def run_tsne(features, model_name):
    """
    Runs t-SNE with fixes for new sklearn.
    n_iter renamed to max_iter in sklearn 1.2+
    """
    print(f"\n  Running t-SNE for {model_name}...")

    # Standardize
    scaler   = StandardScaler()
    features = scaler.fit_transform(features)

    # PCA first if high dimensional
    if features.shape[1] > 50:
        n_comp = min(50,
                     features.shape[0]-1,
                     features.shape[1])
        print(f"  PCA: {features.shape[1]}"
              f" → {n_comp} dims...")
        pca      = PCA(
            n_components=n_comp,
            random_state=SEED
        )
        features = pca.fit_transform(features)
        var      = sum(
            pca.explained_variance_ratio_
        ) * 100
        print(f"  Variance explained: {var:.1f}%")

    print(f"  t-SNE input: {features.shape}")

    # ── FIX: use max_iter not n_iter ──
    try:
        # New scikit-learn (1.2+)
        tsne = TSNE(
            n_components=2,
            perplexity=min(
                30, features.shape[0]//4
            ),
            max_iter=1000,     # ← fixed
            learning_rate='auto',
            init='pca',
            random_state=SEED,
            verbose=0
        )
    except TypeError:
        # Old scikit-learn fallback
        tsne = TSNE(
            n_components=2,
            perplexity=min(
                30, features.shape[0]//4
            ),
            n_iter=1000,       # ← old name
            learning_rate='auto',
            init='pca',
            random_state=SEED,
            verbose=0
        )

    features_2d = tsne.fit_transform(features)
    print(f"  t-SNE done: {features_2d.shape}")

    return features_2d

# ─────────────────────────────────────────────
# PLOT SINGLE MODEL t-SNE
# ─────────────────────────────────────────────
def plot_single(f2d, labels,
                model_name, save=True):

    fig, ax = plt.subplots(figsize=(8, 6))

    for idx, cls in enumerate(CLASS_NAMES):
        mask = labels == idx
        ax.scatter(
            f2d[mask, 0],
            f2d[mask, 1],
            c=COLORS[idx],
            marker=MARKERS[idx],
            label=f"{cls}",
            alpha=0.8,
            s=80,
            edgecolors='white',
            linewidths=0.5
        )

    ax.set_title(
        f"t-SNE — {model_name}",
        fontsize=14, fontweight='bold'
    )
    ax.set_xlabel("t-SNE Dimension 1",
                  fontsize=11)
    ax.set_ylabel("t-SNE Dimension 2",
                  fontsize=11)
    ax.legend(
        title="Class",
        fontsize=11,
        title_fontsize=12,
        markerscale=1.4
    )
    ax.grid(True, alpha=0.25,
            linestyle='--')
    ax.set_facecolor('#f8f9fa')
    plt.tight_layout()

    if save:
        path = f"tsne_{model_name}.png"
        plt.savefig(
            path, dpi=150,
            bbox_inches='tight'
        )
        print(f"  Saved: {path}")

    plt.show()
    plt.close()

# ─────────────────────────────────────────────
# PLOT ALL MODELS COMBINED
# ─────────────────────────────────────────────
def plot_combined(all_f2d, all_labels,
                  all_names):

    n    = len(all_names)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(cols*6, rows*5)
    )

    # Flatten axes
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    axes_flat = [
        ax for row in axes for ax in
        (row if hasattr(row, '__iter__')
         else [row])
    ]

    for idx in range(len(axes_flat)):
        ax = axes_flat[idx]

        if idx < n:
            f2d    = all_f2d[idx]
            labels = all_labels[idx]
            name   = all_names[idx]

            for cidx, cls in enumerate(
                CLASS_NAMES
            ):
                mask = labels == cidx
                ax.scatter(
                    f2d[mask, 0],
                    f2d[mask, 1],
                    c=COLORS[cidx],
                    marker=MARKERS[cidx],
                    label=cls,
                    alpha=0.8,
                    s=60,
                    edgecolors='white',
                    linewidths=0.4
                )

            ax.set_title(
                name, fontsize=13,
                fontweight='bold'
            )
            ax.set_xlabel(
                "t-SNE Dim 1", fontsize=9
            )
            ax.set_ylabel(
                "t-SNE Dim 2", fontsize=9
            )
            ax.legend(fontsize=9,
                      markerscale=1.2)
            ax.grid(True, alpha=0.2,
                    linestyle='--')
            ax.set_facecolor('#f8f9fa')
        else:
            ax.set_visible(False)

    plt.suptitle(
        "t-SNE Feature Visualization\n"
        "XLPE Cable Aging — All Models",
        fontsize=15,
        fontweight='bold'
    )
    plt.tight_layout()

    path = "tsne_ALL_MODELS.png"
    plt.savefig(
        path, dpi=150,
        bbox_inches='tight'
    )
    print(f"\nCombined plot saved: {path}")
    plt.show()
    plt.close()

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    all_f2d    = []
    all_labels = []
    all_names  = []

    for model_name, cfg in available.items():

        print(f"\n{'#'*55}")
        print(f"# {model_name}")
        print(f"{'#'*55}")

        try:
            # Load model
            print(f"  Loading model...")
            model = tf.keras.models.load_model(
                cfg["path"]
            )
            print(f"  Loaded!")

            # Extract features
            features, labels = extract_features(
                model, cfg, model_name
            )

            # Run t-SNE
            f2d = run_tsne(features, model_name)

            # Individual plot
            plot_single(
                f2d, labels,
                model_name, save=True
            )

            # Store for combined
            all_f2d.append(f2d)
            all_labels.append(labels)
            all_names.append(model_name)

            # Free memory
            del model
            tf.keras.backend.clear_session()

            print(f"\n✅ {model_name} complete!")

        except Exception as e:
            print(f"\n❌ {model_name} failed: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Combined plot
    if len(all_names) >= 2:
        print(f"\n{'='*55}")
        print("  Creating combined plot...")
        print(f"  Models: {all_names}")
        print(f"{'='*55}")
        plot_combined(
            all_f2d, all_labels, all_names
        )

    # Summary
    print(f"\n{'='*55}")
    print("  DONE!")
    print(f"{'='*55}")
    print("\nFiles saved:")
    for n in all_names:
        print(f"  tsne_{n}.png")
    if len(all_names) >= 2:
        print("  tsne_ALL_MODELS.png")