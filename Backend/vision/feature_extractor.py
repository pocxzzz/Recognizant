"""
Ensemble feature extractor using Vision Transformer, EfficientNet-B4, and ResNet50.
Combines semantic understanding, visual features, and robustness.
GPU-accelerated with intelligent multi-model fusion.
"""
import numpy as np
import torch
import torch.nn as nn
import cv2
from torchvision import models, transforms
from PIL import Image

# Detect GPU availability
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Feature extractor using device: {_device}")

# Face detection with enhanced preprocessing
_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Models
_vit_model = None
_efficientnet_model = None
_resnet_model = None

# Preprocessing pipelines
_preprocess_vit = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_preprocess_efficientnet = transforms.Compose([
    transforms.Resize(380),
    transforms.CenterCrop(360),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_preprocess_resnet = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def _get_vit_model():
    """Vision Transformer: Semantic understanding."""
    global _vit_model
    if _vit_model is None:
        _vit_model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        _vit_model.eval()
        _vit_model.to(_device)
    return _vit_model

def _get_efficientnet_model():
    """EfficientNet-B4: Visual features and efficiency."""
    global _efficientnet_model
    if _efficientnet_model is None:
        _efficientnet_model = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT)
        _efficientnet_model.classifier = nn.Identity()
        _efficientnet_model.eval()
        _efficientnet_model.to(_device)
    return _efficientnet_model

def _get_resnet_model():
    """ResNet50: Robustness and well-studied features."""
    global _resnet_model
    if _resnet_model is None:
        _resnet_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        _resnet_model.fc = nn.Identity()
        _resnet_model.eval()
        _resnet_model.to(_device)
    return _resnet_model


def detect_face_region(image):
    """Detect and extract face region with CLAHE preprocessing."""
    if isinstance(image, str):
        img = cv2.imread(image)
    else:
        img = image
    
    if img is None:
        return None
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    rect = _face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.08, 
        minNeighbors=4,
        minSize=(60, 60),
        maxSize=(400, 400)
    )
    
    if len(rect) == 0:
        return None
    
    x, y, w, h = max(rect, key=lambda r: r[2] * r[3])
    margin = int(0.15 * max(w, h))
    x = max(0, x - margin)
    y = max(0, y - margin)
    w = min(img.shape[1] - x, w + 2 * margin)
    h = min(img.shape[0] - y, h + 2 * margin)
    
    return img[y:y + h, x:x + w]


def get_embedding(image_path_or_array):
    """
    Extract ensemble embeddings from three architectures.
    ViT (semantic) + EfficientNet (visual) + ResNet (robust).
    Returns concatenated and normalized 2784-dim embedding.
    """
    try:
        # Load image if path provided
        if isinstance(image_path_or_array, str):
            img = cv2.imread(image_path_or_array)
            if img is None:
                print(f"Error: Could not load image {image_path_or_array}")
                return np.zeros(2784, dtype=np.float32)
        else:
            img = image_path_or_array
        
        # Try face detection
        face_region = detect_face_region(img)
        region_to_process = face_region if face_region is not None else img
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(region_to_process, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        
        embeddings = []
        
        with torch.no_grad(), torch.inference_mode():
            # ViT: Semantic features (768 dims)
            try:
                vit_input = _preprocess_vit(img_pil).unsqueeze(0).to(_device)
                vit_model = _get_vit_model()
                features = vit_model._process_input(vit_input)
                n, _, c = features.shape
                batch_class_token = vit_model.class_token.expand(n, -1, -1)
                x = torch.cat([batch_class_token, features], dim=1)
                x = vit_model.encoder(x)
                vit_embedding = x[:, 0]  # Class token (768 dims)
                vit_embedding = torch.nn.functional.normalize(vit_embedding, p=2, dim=1)
                embeddings.append(vit_embedding.squeeze())
            except Exception as e:
                print(f"ViT extraction failed: {e}")
                embeddings.append(torch.zeros(768, device=_device))
            
            # EfficientNet: Visual features (1792 dims)
            try:
                efficientnet_input = _preprocess_efficientnet(img_pil).unsqueeze(0).to(_device)
                efficientnet_model = _get_efficientnet_model()
                efficientnet_embedding = efficientnet_model(efficientnet_input)
                efficientnet_embedding = torch.nn.functional.normalize(efficientnet_embedding, p=2, dim=1)
                embeddings.append(efficientnet_embedding.squeeze())
            except Exception as e:
                print(f"EfficientNet extraction failed: {e}")
                embeddings.append(torch.zeros(1792, device=_device))
            
            # ResNet: Robust features (2048 dims)
            try:
                resnet_input = _preprocess_resnet(img_pil).unsqueeze(0).to(_device)
                resnet_model = _get_resnet_model()
                resnet_embedding = resnet_model(resnet_input)
                resnet_embedding = torch.nn.functional.normalize(resnet_embedding, p=2, dim=1)
                embeddings.append(resnet_embedding.squeeze())
            except Exception as e:
                print(f"ResNet extraction failed: {e}")
                embeddings.append(torch.zeros(2048, device=_device))
        
        # Concatenate all embeddings
        combined = torch.cat(embeddings, dim=0)
        combined = torch.nn.functional.normalize(combined, p=2, dim=0)
        
        return combined.cpu().numpy().astype(np.float32)
    
    except Exception as e:
        print(f"Error extracting ensemble embedding: {e}")
        import traceback
        traceback.print_exc()
        return np.zeros(2784, dtype=np.float32)


def cosine_similarity(a, b):
    """Calculate cosine similarity between two embedding vectors."""
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0 or b_norm == 0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))
