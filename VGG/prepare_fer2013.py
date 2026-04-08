"""
prepare_fer2013.py
==================
Converts FER2013 CSV → folder structure expected by VGG16 FER model:

    fer2013_dataset/
        train/
            angry/   *.png
            disgust/ *.png
            fear/    *.png
            happy/   *.png
            neutral/ *.png
            sad/     *.png
            surprise/*.png
        val/
            angry/   ...
            ...
        test/
            angry/   ...
            ...

Usage:
    1. Download fer2013.csv from Kaggle:
       https://www.kaggle.com/datasets/msambare/fer2013
    2. Place fer2013.csv in the same folder as this script
    3. Run:  python prepare_fer2013.py

The script will create fer2013_dataset/ in the same directory.
"""

import os
import csv
import numpy as np
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────────────

CSV_PATH    = "fer2013.csv"          # path to downloaded CSV
OUTPUT_DIR  = "fer2013_dataset"      # output folder

CLASS_NAMES = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "neutral",
    5: "sad",
    6: "surprise",
}

# FER2013 uses "Training", "PublicTest", "PrivateTest"
SPLIT_MAP = {
    "Training":   "train",
    "PublicTest": "val",
    "PrivateTest":"test",
}

# ── Create output directories ─────────────────────────────────────────────────

def create_dirs():
    for split in ["train", "val", "test"]:
        for class_name in CLASS_NAMES.values():
            os.makedirs(os.path.join(OUTPUT_DIR, split, class_name), exist_ok=True)
    print(f"Created directory structure under '{OUTPUT_DIR}/'")


# ── Convert CSV → images ──────────────────────────────────────────────────────

def convert():
    if not os.path.exists(CSV_PATH):
        print(f"ERROR: '{CSV_PATH}' not found.")
        print("Please download fer2013.csv from:")
        print("  https://www.kaggle.com/datasets/msambare/fer2013")
        print("and place it in the same folder as this script.")
        return

    create_dirs()

    counts = {split: {c: 0 for c in CLASS_NAMES.values()} for split in ["train", "val", "test"]}
    total  = 0

    print(f"Reading {CSV_PATH} ...")

    with open(CSV_PATH, "r") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            label     = int(row["emotion"])
            usage     = row["Usage"].strip()
            pixels    = row["pixels"].strip()

            split      = SPLIT_MAP.get(usage)
            class_name = CLASS_NAMES.get(label)

            if split is None or class_name is None:
                continue

            # Reconstruct 48x48 grayscale image
            pixel_values = np.array(pixels.split(), dtype=np.uint8).reshape(48, 48)
            img = Image.fromarray(pixel_values, mode="L").convert("RGB")  # L→RGB for VGG16

            fname    = f"{class_name}_{i:06d}.png"
            out_path = os.path.join(OUTPUT_DIR, split, class_name, fname)
            img.save(out_path)

            counts[split][class_name] += 1
            total += 1

            if total % 5000 == 0:
                print(f"  Processed {total} images...")

    print(f"\nDone! {total} images saved to '{OUTPUT_DIR}/'")
    print("\nDataset split summary:")
    print(f"{'Class':<12}", end="")
    for split in ["train", "val", "test"]:
        print(f"  {split:>10}", end="")
    print()
    print("-" * 46)
    for class_name in CLASS_NAMES.values():
        print(f"{class_name:<12}", end="")
        for split in ["train", "val", "test"]:
            print(f"  {counts[split][class_name]:>10}", end="")
        print()
    print("-" * 46)
    print(f"{'TOTAL':<12}", end="")
    for split in ["train", "val", "test"]:
        print(f"  {sum(counts[split].values()):>10}", end="")
    print()

    print(f"""
Next steps:
-----------
1. Open vgg16_fer_xai.py and find the training section at the bottom of main()
2. Uncomment these lines and update the path:

    train_ds     = FERDataset("fer2013_dataset", split="train")
    val_ds       = FERDataset("fer2013_dataset", split="val")
    train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=4)
    history      = train(model, train_loader, val_loader)
    plot_training_history(history, save_path="training_curves.png")

3. Run:  python vgg16_fer_xai.py
""")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    convert()
