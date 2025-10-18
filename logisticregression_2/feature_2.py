"""
vit_extract_and_softmax_train.py

- Extract features using torchvision ViT (vit_b_16 pretrained)
- Save X_train/val/test .npy
- Train Softmax Regression (NumPy) using those features
- Save model as softmax_model.pkl
- Plot confusion matrices for train/val/test

Usage: adjust DATA_ROOT then run in PyCharm (Python 3.10).
"""

import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights  # requires torchvision recent
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ---------------- CONFIG ----------------
DATA_ROOT = r"D:\HOMEWORK\dataset_1\dataset"  # <-- change to your dataset folder
SPLITS = ["train\phone", "val\phone", "test\phone"]

# Map folder names to numeric labels (match your folder names exactly)
LABEL_MAP = {
    "non-phone": 0,
    "defective": 1,
    "non-defective": 2
}

# --- KHÔI PHỤC: Bật lại thư mục outputs ---
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ViT config
BATCH_SIZE = 16  # giảm nếu thiếu VRAM
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Augmentation choices (kept from your original)
DO_AUGMENT = True
ROTATE_ANGLE = 10  # degrees
NOISE_VAR = 0.005  # variance for gaussian noise

# Image extensions allowed
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Softmax training hyperparams (you can tune)
LR = 0.01
LAMBDA = 0.01
EPOCHS = 200

# ---------------- Helpers ----------------

def find_class_dirs(root_split_dir):
    """
    Walk the split folder and return a list of tuples (class_name, dir_path)
    where class_name is in LABEL_MAP. Allows class dirs nested under a folder (your structure).
    """
    found = []
    for dirpath, dirnames, filenames in os.walk(root_split_dir):
        basename = os.path.basename(dirpath)
        if basename in LABEL_MAP:
            found.append((basename, dirpath))
    return found


def load_images_from_folder(root_folder, label, images_list, labels_list):
    # Duyệt toàn bộ thư mục con
    for dirpath, _, filenames in os.walk(root_folder):
        for f in filenames:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                img_path = os.path.join(dirpath, f)
                images_list.append(img_path)
                labels_list.append(label)

def load_image_rgb(path):
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img

def augment_image_pil(img: Image.Image):
    aug_list = []
    # flip
    aug_list.append(Image.fromarray(np.array(Image.Image.transpose(img, Image.FLIP_LEFT_RIGHT))) if False else ImageOps_mirror(img))
    # rotate
    aug_list.append(img.rotate(ROTATE_ANGLE, resample=Image.BILINEAR, expand=False))
    # noise
    arr = np.asarray(img).astype(np.float32) / 255.0
    noise = np.random.normal(loc=0.0, scale=np.sqrt(NOISE_VAR), size=arr.shape)
    noisy = np.clip(arr + noise, 0.0, 1.0)
    noisy_img = Image.fromarray((noisy * 255).astype(np.uint8))
    aug_list.append(noisy_img)
    return aug_list

# PIL mirror helper (kept here to avoid extra import issues)
def ImageOps_mirror(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)

def list_images_in_dir(dir_path):
    """
    Finds all image files in a directory (and subdirectories)
    that match the extensions in IMG_EXTS.
    """
    filepaths = []
    if not os.path.isdir(dir_path):
        print(f"Warning: Path is not a directory: {dir_path}")
        return filepaths

    # os.walk cho phép tìm ảnh ngay cả khi chúng nằm trong thư mục con
    for root, _, filenames in os.walk(dir_path):
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in IMG_EXTS:
                filepaths.append(os.path.join(root, fname))
    return filepaths


# ---------------- ViT model setup (torchvision) ----------------
print("Device:", DEVICE)
print("Loading torchvision ViT (vit_b_16) pretrained weights...")

try:
    weights = ViT_B_16_Weights.IMAGENET1K_V1
    transform_for_model = weights.transforms()
    vit = vit_b_16(weights=weights).to(DEVICE)
except Exception:
    print("Fallback: torchvision weights API not available; trying pretrained=True and manual transforms.")
    vit = vit_b_16(pretrained=True).to(DEVICE)
    transform_for_model = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.255])
    ])

vit.eval()

if hasattr(vit, "heads"):
    try:
        vit.heads = nn.Identity()
    except Exception:
        if hasattr(vit.heads, "head"):
            vit.heads.head = nn.Identity()
elif hasattr(vit, "head"):
    try:
        vit.head = nn.Identity()
    except Exception:
        pass

if not callable(transform_for_model):
    transform_for_model = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

with torch.no_grad():
    dummy = torch.zeros(1, 3, 224, 224).to(DEVICE)
    try:
        feat = vit(dummy)
        if isinstance(feat, torch.Tensor):
            FEATURE_DIM = feat.shape[1]
        else:
            FEATURE_DIM = feat[0].shape[1] if isinstance(feat, (list, tuple)) else 768
    except Exception:
        FEATURE_DIM = 768

print("Inferred feature dim:", FEATURE_DIM)

# ---------------- Extraction routines ----------------

def extract_features_from_paths(paths):
    if len(paths) == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    all_feats = []
    for i in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[i:i+BATCH_SIZE]
        imgs = [load_image_rgb(p) for p in batch_paths]
        inputs = [transform_for_model(img) for img in imgs]
        batch_tensor = torch.stack(inputs, dim=0).to(DEVICE)
        with torch.no_grad():
            out = vit(batch_tensor)
            if isinstance(out, (list, tuple)):
                out = out[0]
            if out.dim() == 3:
                out = out[:, 0, :]
            feats = out.cpu().numpy()
        all_feats.append(feats)
    return np.vstack(all_feats)

def build_dataset_for_split(split):
    split_dir = os.path.join(DATA_ROOT, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Split folder not found: {split_dir}")

    class_dirs = find_class_dirs(split_dir)
    if len(class_dirs) == 0:
        raise ValueError(f"No class folders found under {split_dir}. Looking for: {list(LABEL_MAP.keys())}")

    X_list = []
    y_list = []

    for class_name, class_folder in class_dirs:
        label = LABEL_MAP[class_name]
        print(f"Processing class '{class_name}' in {class_folder} -> label {label}")
        filepaths = list_images_in_dir(class_folder)
        if len(filepaths) == 0:
            print("  Warning: no images found.")
            continue

        feats_orig = extract_features_from_paths(filepaths)
        X_list.append(feats_orig)
        y_list.append(np.full((feats_orig.shape[0],), label, dtype=np.int64))

        if DO_AUGMENT:
            aug_imgs = []
            for p in filepaths:
                pil = load_image_rgb(p)
                aug_imgs.append(pil.transpose(Image.FLIP_LEFT_RIGHT))
                aug_imgs.append(pil.rotate(ROTATE_ANGLE, resample=Image.BILINEAR, expand=False))
                arr = np.asarray(pil).astype(np.float32) / 255.0
                noise = np.random.normal(loc=0.0, scale=np.sqrt(NOISE_VAR), size=arr.shape)
                noisy = np.clip(arr + noise, 0.0, 1.0)
                noisy_img = Image.fromarray((noisy * 255).astype(np.uint8))
                aug_imgs.append(noisy_img)

            for i in range(0, len(aug_imgs), BATCH_SIZE):
                batch_imgs = aug_imgs[i:i+BATCH_SIZE]
                inputs = [transform_for_model(img) for img in batch_imgs]
                batch_tensor = torch.stack(inputs, dim=0).to(DEVICE)
                with torch.no_grad():
                    out = vit(batch_tensor)
                    if isinstance(out, (list, tuple)):
                        out = out[0]
                    if out.dim() == 3:
                        out = out[:, 0, :]
                    feats = out.cpu().numpy()
                X_list.append(feats)
                y_list.append(np.full((feats.shape[0],), label, dtype=np.int64))

    if len(X_list) == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    rng = np.random.RandomState(42)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]

# ---------------- Softmax (NumPy) training ----------------

def softmax_np(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)

def compute_loss(X, y, W, b, lambd):
    m = X.shape[0]
    scores = X @ W + b
    probs = softmax_np(scores)
    y_onehot = np.zeros_like(probs)
    y_onehot[np.arange(m), y] = 1
    ce = -np.sum(y_onehot * np.log(probs + 1e-12)) / m
    reg = (lambd / (2*m)) * np.sum(W**2)
    return ce + reg

def compute_acc(X, y, W, b):
    scores = X @ W + b
    probs = softmax_np(scores)
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == y)

def train_softmax(X_train, y_train, X_val, y_val, X_test, y_test, lr=0.01, lambd=0.01, epochs=200):
    m, n = X_train.shape
    n_classes = len(np.unique(y_train))
    W = np.zeros((n, n_classes), dtype=np.float32)
    b = np.zeros((n_classes,), dtype=np.float32)

    for epoch in range(1, epochs+1):
        scores = X_train @ W + b
        probs = softmax_np(scores)
        y_onehot = np.zeros_like(probs)
        y_onehot[np.arange(m), y_train] = 1

        dW = (X_train.T @ (probs - y_onehot)) / m + (lambd/m) * W
        db = np.mean(probs - y_onehot, axis=0)

        W -= lr * dW
        b -= lr * db

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            train_loss = compute_loss(X_train, y_train, W, b, lambd)
            val_loss   = compute_loss(X_val, y_val, W, b, lambd)
            test_loss  = compute_loss(X_test, y_test, W, b, lambd)
            train_acc = compute_acc(X_train, y_train, W, b)
            val_acc   = compute_acc(X_val, y_val, W, b)
            test_acc  = compute_acc(X_test, y_test, W, b)
            print(f"Epoch {epoch} | TrainLoss={train_loss:.4f}, ValLoss={val_loss:.4f}, TestLoss={test_loss:.4f} | "
                  f"TrainAcc={train_acc:.4f}, ValAcc={val_acc:.4f}, TestAcc={test_acc:.4f}")

    return W, b

def plot_confusion_matrix(y_true, y_pred, classes=None, title='Confusion Matrix'):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title(title)
    plt.show()

# ---------------- Main ----------------
if __name__ == "__main__":
    # 1) Extract features for each split
    feats = {}
    for split in SPLITS:
        # --- KHÔI PHỤC: Bật lại cơ chế cache ---
        safe_split_name = split.replace(os.path.sep, '_')
        out_x = os.path.join(OUT_DIR, f"X_{safe_split_name}.npy")
        out_y = os.path.join(OUT_DIR, f"y_{safe_split_name}.npy")

        if os.path.exists(out_x) and os.path.exists(out_y):
            print(f"[{split}] loading cached features...")
            X = np.load(out_x)
            y = np.load(out_y)
            print(f"  shapes X={X.shape}, y={y.shape}")
        else:
            print(f"[{split}] extracting features (this can take time)...")
            X, y = build_dataset_for_split(split)
            print(f"  extracted shapes X={X.shape}, y={y.shape}")
            np.save(out_x, X)
            np.save(out_y, y)
            print(f"  saved to {out_x}, {out_y}")
        feats[split] = (X, y)


    X_train, y_train = feats["train\phone"]
    X_val, y_val     = feats["val\phone"]
    X_test, y_test   = feats["test\phone"]

    # 2) Standardize features using train mean/std (important!)
    mean = X_train.mean(axis=0, keepdims=True)
    std  = X_train.std(axis=0, keepdims=True) + 1e-12
    X_train_std = (X_train - mean) / std
    X_val_std   = (X_val - mean) / std
    X_test_std  = (X_test - mean) / std

    # --- KHÔI PHỤC: Bật lại lưu scaler ---
    np.save(os.path.join(OUT_DIR, "scaler_mean.npy"), mean)
    np.save(os.path.join(OUT_DIR, "scaler_std.npy"), std)

    # 3) Train softmax (NumPy)
    W, b = train_softmax(X_train_std.astype(np.float32), y_train.astype(np.int64),
                        X_val_std.astype(np.float32), y_val.astype(np.int64),
                        X_test_std.astype(np.float32), y_test.astype(np.int64),
                        lr=LR, lambd=LAMBDA, epochs=EPOCHS)

    # --- KHÔI PHỤC: Bật lại lưu model ---
    # 4) Save model
    model_dict = {"W": W, "b": b, "mean": mean, "std": std, "label_map": LABEL_MAP}
    with open(os.path.join(OUT_DIR, "softmax_model.pkl"), "wb") as f:
        pickle.dump(model_dict, f)
    print(f"Saved softmax_model.pkl to {OUT_DIR}/")

    # 5) Predictions and confusion matrices
    preds_train = np.argmax(softmax_np(X_train_std @ W + b), axis=1)
    preds_val   = np.argmax(softmax_np(X_val_std @ W + b), axis=1)
    preds_test  = np.argmax(softmax_np(X_test_std @ W + b), axis=1)

    class_names = [k for k, v in sorted(LABEL_MAP.items(), key=lambda x: x[1])]
    plot_confusion_matrix(y_train, preds_train, classes=class_names, title="Train Confusion Matrix")
    plot_confusion_matrix(y_val, preds_val, classes=class_names, title="Val Confusion Matrix")
    plot_confusion_matrix(y_test, preds_test, classes=class_names, title="Test Confusion Matrix")

    print("Done.")