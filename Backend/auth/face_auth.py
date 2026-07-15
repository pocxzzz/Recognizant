"""
Offline face recognition using OpenCV's built-in Haar cascade (detection)
and LBPH recognizer (identification). No internet, no dlib required.
"""
import os
import base64
import numpy as np
import cv2

from config import FACES_DIR, FACE_MODEL_PATH, FACE_CONFIDENCE_THRESHOLD, SAMPLES_PER_USER

_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = cv2.CascadeClassifier(_CASCADE_PATH)


def decode_base64_image(data_url):
    """Convert a 'data:image/jpeg;base64,...' string from the browser into a cv2 BGR image."""
    header, encoded = data_url.split(",", 1) if "," in data_url else (None, data_url)
    binary = base64.b64decode(encoded)
    arr = np.frombuffer(binary, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def detect_face(gray_img):
    """Return the largest detected face rectangle (x, y, w, h), or None."""
    faces = _face_cascade.detectMultiScale(
        gray_img, 
        scaleFactor=1.08,  # Finer search
        minNeighbors=4,    # Slightly relaxed
        minSize=(60, 60),
        maxSize=(400, 400)
    )
    if len(faces) == 0:
        return None
    return max(faces, key=lambda r: r[2] * r[3])


def extract_face_gray(img, size=(200, 200)):
    """Detect + crop + normalize a face with enhanced preprocessing."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # CLAHE for better contrast in varying lighting
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    rect = detect_face(gray)
    if rect is None:
        return None
    
    x, y, w, h = rect
    face = gray[y:y + h, x:x + w]
    face = cv2.resize(face, size)
    return face


def save_face_samples(username, face_label, frames):
    """
    frames: list of base64 data-url strings captured from the webcam during signup.
    Saves cropped face images to Backend/database/faces/<face_label>/
    Returns the number of usable samples saved.
    """
    user_dir = os.path.join(FACES_DIR, str(face_label))
    os.makedirs(user_dir, exist_ok=True)
    saved = 0
    for i, frame_data in enumerate(frames):
        img = decode_base64_image(frame_data)
        if img is None:
            continue
        face = extract_face_gray(img)
        if face is None:
            continue
        cv2.imwrite(os.path.join(user_dir, f"{i:03d}.png"), face)
        saved += 1
    return saved


def train_model():
    """
    Re-trains the LBPH recognizer with optimized parameters.
    Uses data augmentation (rotations) to improve robustness.
    """
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=2,           # Larger radius for better features
        neighbors=16,       # More neighbors = more robust
        grid_x=10,          # Better spatial resolution
        grid_y=10
    )
    images, labels = [], []

    if not os.path.isdir(FACES_DIR):
        return False

    for label_name in os.listdir(FACES_DIR):
        label_dir = os.path.join(FACES_DIR, label_name)
        if not os.path.isdir(label_dir):
            continue
        try:
            label_id = int(label_name)
        except ValueError:
            continue
        
        for fname in os.listdir(label_dir):
            path = os.path.join(label_dir, fname)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                images.append(img)
                labels.append(label_id)
                
                # Data augmentation: slight rotations for robustness
                for angle in [-10, 10]:
                    h, w = img.shape
                    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
                    rotated = cv2.warpAffine(img, M, (w, h))
                    images.append(rotated)
                    labels.append(label_id)

    if not images:
        return False

    recognizer.train(images, np.array(labels))
    recognizer.save(FACE_MODEL_PATH)
    return True


def recognize_face(frame_data):
    """
    frame_data: base64 data-url string from webcam during login.
    Returns (face_label, confidence) if a confident match is found, else (None, None).
    Lower LBPH confidence = better match.
    """
    if not os.path.exists(FACE_MODEL_PATH):
        return None, None

    img = decode_base64_image(frame_data)
    if img is None:
        return None, None

    face = extract_face_gray(img)
    if face is None:
        return None, None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(FACE_MODEL_PATH)
    label, confidence = recognizer.predict(face)

    if confidence <= FACE_CONFIDENCE_THRESHOLD:
        return label, confidence
    return None, confidence
