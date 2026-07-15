"""
Generates a descriptive write-up of the uploaded image for the Information
interface, without any online API.

Two modes:
  1. If `transformers` + a downloaded BLIP model are available locally, use
     that for a natural-language caption (best quality, works offline once
     the model files are cached on disk).
  2. Otherwise, fall back to a rule-based description built from OpenCV
     analysis (dominant colors, brightness, detected face, best dataset
     match category, etc). This always works with zero extra downloads.
"""
import cv2
import numpy as np

from auth.face_auth import _face_cascade

_eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

_blip_processor = None
_blip_model = None
_blip_checked = False


def _try_load_blip():
    global _blip_processor, _blip_model, _blip_checked
    if _blip_checked:
        return _blip_processor is not None
    _blip_checked = True
    try:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        return True
    except Exception:
        _blip_processor = None
        _blip_model = None
        return False


def _dominant_colors(img, k=3):
    small = cv2.resize(img, (100, 100)).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(small, k, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS)
    counts = np.bincount(labels.flatten())
    order = np.argsort(-counts)
    names = []
    for idx in order:
        b, g, r = centers[idx]
        names.append(_closest_color_name(r, g, b))
    return names


def _closest_color_name(r, g, b):
    palette = {
        "black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128),
        "red": (200, 30, 30), "orange": (230, 130, 40), "yellow": (220, 210, 40),
        "green": (40, 160, 60), "blue": (40, 80, 200), "navy": (20, 30, 90),
        "purple": (130, 50, 160), "brown": (110, 70, 40), "beige": (215, 195, 160),
        "silver": (190, 190, 195), "gold": (200, 170, 60), "pink": (230, 140, 170),
    }
    best_name, best_dist = "neutral-toned", float("inf")
    for name, (pr, pg, pb) in palette.items():
        dist = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
        if dist < best_dist:
            best_dist, best_name = dist, name
    return best_name


def _detect_circles(img):
    """Detect circular shapes (watch/clock faces, coins, wheels, buttons, dials)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    h, w = gray.shape
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min(h, w) // 2,
        param1=100, param2=40, minRadius=min(h, w) // 8, maxRadius=min(h, w) // 2,
    )
    return circles


def _largest_contour_shape(img):
    """
    Classify the single largest foreground shape as roughly 'circular',
    'rectangular', 'elongated', or None if nothing stands out.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    img_area = img.shape[0] * img.shape[1]
    if area < img_area * 0.03:
        return None  # too small / noisy to be meaningful

    x, y, w, h = cv2.boundingRect(largest)
    aspect = max(w, h) / max(1, min(w, h))
    perimeter = cv2.arcLength(largest, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0

    if circularity > 0.75:
        return "circular"
    if aspect > 2.2:
        return "elongated"
    if 0.8 <= aspect <= 1.3 and circularity < 0.7:
        return "rectangular"
    return "irregular"


def _object_hint(img):
    """
    Best-effort, dataset-free guess at common object types using shape +
    color heuristics. Returns a plain-language phrase or None if no
    confident guess can be made.
    """
    circles = _detect_circles(img)
    shape = _largest_contour_shape(img)
    colors = _dominant_colors(img, k=3)
    metallic = any(c in ("silver", "gray", "gold") for c in colors)

    # A large circle centered on an image with a vertically elongated outline
    # is a strong cue for a wristwatch: the face is centered and the strap
    # continues above and below it.  Check this before generic circle hints.
    if circles is not None:
        height, width = img.shape[:2]
        for x, y, radius in np.round(circles[0]).astype(int):
            centered = abs(x - width / 2) <= width * 0.18 and abs(y - height / 2) <= height * 0.18
            large_face = radius >= min(height, width) * 0.28
            portrait = height >= width * 1.1
            if centered and large_face and portrait:
                return "a wristwatch with a round face and strap"

    if circles is not None or shape == "circular":
        if metallic:
            return "a round metallic object"
        return "a round object"

    if shape == "elongated":
        return "an elongated object such as a bottle, tool, or accessory strap"

    if shape == "rectangular":
        return "a rectangular object such as a book, box, phone, or screen"

    return None


def _detect_face_region(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    image_area = img.shape[0] * img.shape[1]
    verified_faces = []
    for x, y, w, h in faces:
        # Haar cascades often mistake vehicle windscreens, headlights, and
        # patterned backgrounds for faces.  Require a substantial face region
        # plus at least one eye-like feature inside it before describing a
        # whole image as a person.
        if (w * h) / image_area < 0.025:
            continue
        roi = gray[y:y + h, x:x + w]
        eyes = _eye_cascade.detectMultiScale(roi, 1.1, 4, minSize=(12, 12))
        if len(eyes) >= 1:
            verified_faces.append((x, y, w, h))
    return len(verified_faces) > 0, verified_faces


def _brightness_label(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = gray.mean()
    if mean < 70:
        return "dim / low-light"
    if mean > 190:
        return "bright / well-lit"
    return "evenly lit"


def _confidence_word(score):
    if score >= 0.75:
        return "clearly"
    if score >= 0.45:
        return "likely"
    return "possibly"


def _rule_based_description(image_path, top_matches):
    img = cv2.imread(image_path)
    if img is None:
        return "Unable to read the image for analysis."

    colors = _dominant_colors(img)
    brightness = _brightness_label(img)
    has_face, faces = _detect_face_region(img)
    multiple_faces = has_face and len(faces) > 1
    
    # Try to get object hint first
    object_hint = _object_hint(img)

    # --- Lead sentence: prioritize dataset matches, then faces, then object detection ---
    
    # Check for dataset matches first (highest confidence)
    if top_matches and top_matches[0]["score"] >= 0.35:
        category = top_matches[0]["category"].replace("_", " ").title()
        word = _confidence_word(top_matches[0]["score"])
        lead = f"This is {word} a photo of {category}."
    
    # Check for faces
    elif has_face:
        if multiple_faces:
            lead = f"This shows {len(faces)} people's faces."
        else:
            lead = "This shows a person's face."
    
    # Use object shape/color heuristics
    elif object_hint:
        lead = f"This appears to show {object_hint}."
    
    # Generic fallback
    else:
        lead = "This appears to be a general photo or scene."

    # --- Supporting detail line ---
    detail = f" Dominant colors are {', '.join(colors)}, and the lighting is {brightness}."

    return f"{lead}{detail}"


def describe_image(image_path, top_matches=None):
    top_matches = top_matches or []

    # Try BLIP first with error handling
    if _try_load_blip():
        try:
            from PIL import Image
            import torch
            img = Image.open(image_path).convert("RGB")
            
            # Use GPU if available
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _blip_model.to(device)
            
            inputs = _blip_processor(img, return_tensors="pt").to(device)
            with torch.no_grad():
                out = _blip_model.generate(**inputs, max_new_tokens=100)
            caption = _blip_processor.decode(out[0], skip_special_tokens=True)
            
            cv_img = cv2.imread(image_path)
            colors = _dominant_colors(cv_img) if cv_img is not None else []
            brightness = _brightness_label(cv_img) if cv_img is not None else ""
            detail = f" Dominant colors are {', '.join(colors)}, and the lighting is {brightness}." if colors else ""
            return f"{caption.capitalize()}.{detail}"
        except Exception as e:
            print(f"BLIP generation failed: {e}")
            # Fall through to rule-based
    
    return _rule_based_description(image_path, top_matches)
