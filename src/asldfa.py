# split_dataset.py
# Run this ONCE to create train/test folders

import os, shutil, random

SOURCE     = "dataset"     # your current folder
TRAIN_DIR  = "dataset/train"
TEST_DIR   = "dataset/test"
TEST_RATIO = 0.2           # 20% for testing
SEED       = 42

random.seed(SEED)

classes = ['h', 'l', 'm', 'vl']

for cls in classes:
    src = os.path.join(SOURCE, cls)
    images = os.listdir(src)
    random.shuffle(images)

    split = int(len(images) * (1 - TEST_RATIO))
    train_imgs = images[:split]
    test_imgs  = images[split:]

    # Create folders
    os.makedirs(os.path.join(TRAIN_DIR, cls), exist_ok=True)
    os.makedirs(os.path.join(TEST_DIR,  cls), exist_ok=True)

    # Copy files
    for img in train_imgs:
        shutil.copy(
            os.path.join(src, img),
            os.path.join(TRAIN_DIR, cls, img)
        )
    for img in test_imgs:
        shutil.copy(
            os.path.join(src, img),
            os.path.join(TEST_DIR, cls, img)
        )

    print(f"{cls}: {len(train_imgs)} train, "
          f"{len(test_imgs)} test")

print("\nDataset split complete!")