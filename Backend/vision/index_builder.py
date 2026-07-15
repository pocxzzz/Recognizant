"""
Run this once (and again any time you add/replace images in Backend/data/sample_dataset/)
to build the similarity search index:

    cd Recognizant/Backend
    python vision/index_builder.py

Put your Kaggle dataset images (e.g. Caltech-256) under Backend/data/sample_dataset/,
organized however you like (subfolders are fine, it walks recursively).
"""
import os
import pickle
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Backend/

from config import DATASET_DIR, INDEX_PATH
from vision.feature_extractor import get_embedding

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_index():
    entries = []
    count = 0
    for root, _, files in os.walk(DATASET_DIR):
        for fname in files:
            if os.path.splitext(fname)[1].lower() not in VALID_EXT:
                continue
            path = os.path.join(root, fname)
            try:
                embedding = get_embedding(path)
            except Exception as e:
                print(f"Skipping {path}: {e}")
                continue
            # Category label inferred from the immediate parent folder name
            category = os.path.basename(root)
            entries.append({"path": path, "category": category, "embedding": embedding})
            count += 1
            if count % 100 == 0:
                print(f"Indexed {count} images...")

    with open(INDEX_PATH, "wb") as f:
        pickle.dump(entries, f)

    print(f"Done. Indexed {count} images total -> {INDEX_PATH}")


if __name__ == "__main__":
    if not os.path.isdir(DATASET_DIR) or not os.listdir(DATASET_DIR):
        print(f"No images found in {DATASET_DIR}.")
        print("Download a Kaggle dataset (e.g. 'Caltech-256 Image Dataset') and extract")
        print(f"its category folders into: {DATASET_DIR}")
    else:
        build_index()
