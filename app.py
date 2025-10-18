import streamlit as st
import pickle
import numpy as np
import os
import torch
from torchvision import transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights
from PIL import Image

# =======================
# 1. Cấu hình & Tải mô hình
# =======================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- SỬA LỖI: Sử dụng đường dẫn tuyệt đối để đảm bảo luôn tìm thấy tệp ---
# Lấy đường dẫn đến thư mục chứa tệp app.py này
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Tạo đường dẫn tuyệt đối đến tệp mô hình
MODEL_PATH = os.path.join(SCRIPT_DIR, "outputs", "softmax_model.pkl")


# Dùng cache của Streamlit để không phải tải lại mô hình mỗi lần tương tác
@st.cache_resource
def load_models():
    """Tải mô hình ViT và mô hình Softmax đã huấn luyện."""
    # 1. Tải mô hình ViT để trích xuất đặc trưng
    try:
        weights = ViT_B_16_Weights.IMAGENET1K_V1
        transform_for_vit = weights.transforms()
        vit_model = vit_b_16(weights=weights).to(DEVICE)
    except Exception:
        st.warning("Không thể tải weights mới của ViT, thử phương pháp cũ.")
        vit_model = vit_b_16(pretrained=True).to(DEVICE)
        transform_for_vit = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.456, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    # Loại bỏ lớp phân loại cuối cùng của ViT để lấy đặc trưng
    if hasattr(vit_model, "heads"):
        vit_model.heads.head = torch.nn.Identity()
    else:
        vit_model.head = torch.nn.Identity()
    vit_model.eval()

    # 2. Tải mô hình Softmax đã huấn luyện
    if not os.path.exists(MODEL_PATH):
        st.error(f"Lỗi: Không tìm thấy tệp mô hình tại '{MODEL_PATH}'.")
        st.info(
            "Hãy chắc chắn rằng bạn đã chạy tệp 'feature_2.py' thành công để tạo ra tệp 'softmax_model.pkl' trong thư mục 'outputs'.")
        # --- SỬA LỖI ---
        # Trả về 7 giá trị None để khớp với số lượng biến cần giải nén
        return None, None, None, None, None, None, None

    with open(MODEL_PATH, "rb") as f:
        softmax_model = pickle.load(f)

    W = softmax_model["W"]
    b = softmax_model["b"]
    feature_mean = softmax_model["mean"]
    feature_std = softmax_model["std"]

    # --- SỬA LỖI KeyError ---
    # Đảo ngược label_map để có thể tra cứu tên nhãn từ chỉ số dự đoán
    original_label_map = softmax_model["label_map"]  # Dạng {"name": index}
    label_map = {v: k for k, v in original_label_map.items()}  # Chuyển thành {index: "name"}

    return vit_model, transform_for_vit, W, b, feature_mean, feature_std, label_map


# Tải tất cả các mô hình và dữ liệu cần thiết
vit_model, transform_for_vit, W, b, feature_mean, feature_std, label_map = load_models()


# =======================
# 2. Các hàm xử lý
# =======================
def extract_vit_features(pil_image, vit, transform, device):
    """Trích xuất vector đặc trưng từ ảnh PIL bằng ViT."""
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    img_t = transform(pil_image)
    batch_t = torch.unsqueeze(img_t, 0).to(device)

    with torch.no_grad():
        features = vit(batch_t)

    # Chuyển features về numpy array trên CPU
    return features.cpu().numpy()


def softmax(z):
    """Tính toán hàm softmax."""
    if z.ndim == 1:
        z = z.reshape(1, -1)
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def predict(X_feature):
    """Dự đoán từ vector đặc trưng đã chuẩn hóa."""
    scores = X_feature @ W + b
    probs = softmax(scores)
    preds = np.argmax(probs, axis=1)
    return preds, probs


# =======================
# 3. Giao diện Streamlit
# =======================
st.title("Phân loại ảnh điện thoại (ViT + Softmax)")
st.write(
    "Ứng dụng này sử dụng mô hình Vision Transformer (ViT) để trích xuất đặc trưng và một bộ phân loại Softmax để dự đoán trạng thái của điện thoại.")

if vit_model is None:
    st.stop()  # Dừng ứng dụng nếu không tải được mô hình

uploaded_file = st.file_uploader("Tải lên một ảnh để dự đoán", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Đọc ảnh bằng PIL
    image = Image.open(uploaded_file)

    st.image(image, caption="Ảnh bạn đã tải lên", use_column_width=True)

    with st.spinner('Đang trích xuất đặc trưng và dự đoán...'):
        # 1. Trích xuất đặc trưng ViT
        vit_features = extract_vit_features(image, vit_model, transform_for_vit, DEVICE)

        # 2. Chuẩn hóa đặc trưng (bước cực kỳ quan trọng)
        standardized_features = (vit_features - feature_mean) / feature_std

        # 3. Dự đoán
        pred_class, probs = predict(standardized_features)

        st.write("---")
        st.subheader("🎉 Kết quả dự đoán")

        # --- SỬA LỖI KeyError ---
        # Chuyển chỉ số dự đoán (np.int64) thành kiểu int tiêu chuẩn của Python
        predicted_label_index = int(pred_class[0])
        predicted_label_name = label_map[predicted_label_index]

        if predicted_label_name == "defective":
            st.error(f"👉 Dự đoán: {predicted_label_name.upper()} (Lỗi)")
        elif predicted_label_name == "non-defective":
            st.success(f"👉 Dự đoán: {predicted_label_name.upper()} (Không lỗi)")
        else:
            st.warning(f"👉 Dự đoán: {predicted_label_name.upper()}")

        st.subheader("📊 Xác suất dự đoán cho từng lớp:")
        for i, p in enumerate(probs[0]):
            class_name = label_map[i]
            st.write(f"- **{class_name}**: `{p:.4f}`")