import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Excel "database" files
DATABASE_DIR = os.path.join(BASE_DIR, "database")
USERS_XLSX = os.path.join(DATABASE_DIR, "users.xlsx")
LOG_XLSX = os.path.join(DATABASE_DIR, "image_log.xlsx")

# Face data (one folder per user, storing face sample images used to train LBPH)
FACES_DIR = os.path.join(DATABASE_DIR, "faces")
FACE_MODEL_PATH = os.path.join(DATABASE_DIR, "face_model.yml")
FACE_LABELS_PATH = os.path.join(DATABASE_DIR, "face_labels.xlsx")

# Uploaded / captured images from users during scanning
UPLOADS_DIR = os.path.join(BASE_DIR, "static", "uploads")

# Reference dataset used for "similar images" search (e.g. Caltech-256 subset from Kaggle)
DATASET_DIR = os.path.join(BASE_DIR, "data", "sample_dataset")
INDEX_PATH = os.path.join(BASE_DIR, "data", "image_index.pkl")

# Similarity search settings
TOP_N_MATCHES = 8
MIN_SIMILARITY_THRESHOLD = 0.48  # Ensemble: tuned for 2784-dim fused embeddings

# Face recognition settings
FACE_CONFIDENCE_THRESHOLD = 65  # LBPH: lower distance = better match; below this = accept (improved from 70)
SAMPLES_PER_USER = 15  # number of face frames captured during signup

os.makedirs(DATABASE_DIR, exist_ok=True)
os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
