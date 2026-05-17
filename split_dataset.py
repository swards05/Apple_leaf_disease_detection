import os
import random
import shutil

# =========================
# PATHS
# =========================
SOURCE_DIR = "dataset/raw"

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"
TEST_DIR = "dataset/test"

# =========================
# SPLIT RATIOS
# =========================
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15

random.seed(42)

# =========================
# CREATE OUTPUT FOLDERS
# =========================
for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    os.makedirs(split_dir, exist_ok=True)

# =========================
# PROCESS EACH CLASS
# =========================
classes = os.listdir(SOURCE_DIR)

for cls in classes:

    class_path = os.path.join(SOURCE_DIR, cls)

    if not os.path.isdir(class_path):
        continue

    images = [
        img for img in os.listdir(class_path)
        if img.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.shuffle(images)

    total = len(images)

    train_count = int(total * TRAIN_SPLIT)
    val_count = int(total * VAL_SPLIT)

    train_imgs = images[:train_count]
    val_imgs = images[train_count:train_count + val_count]
    test_imgs = images[train_count + val_count:]

    # Create class folders
    for split_name in ["train", "val", "test"]:
        os.makedirs(f"dataset/{split_name}/{cls}", exist_ok=True)

    # Copy files
    for img in train_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(TRAIN_DIR, cls, img)
        )

    for img in val_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(VAL_DIR, cls, img)
        )

    for img in test_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(TEST_DIR, cls, img)
        )

    print(f"✅ {cls} done!")

print("\n🎉 Dataset split completed successfully!")