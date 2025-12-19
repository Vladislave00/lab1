# app/streamlit_app.py
import os
import sys
import json
import numpy as np
from PIL import Image
import onnxruntime as ort
import streamlit as st

# --- чтобы работал импорт experiments, если запускаем через `streamlit run app/streamlit_app.py`
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
# ---

# Поддержка AVIF (если плагин установлен)
try:
    import pillow_avif  # noqa: F401
except Exception:
    pass

from experiments.onnx_infer_utils import preprocess_image_pil

# Параметры из окружения (можно и без них — будут дефолты)
CLASSES_PATH = os.environ.get("CLASSES_PATH", os.path.join(PROJECT_ROOT, "models", "classes.json"))
ONNX_PATH = os.environ.get("ONNX_PATH", os.path.join(PROJECT_ROOT, "models", "mobilenetv3_small_100.onnx"))

# Загрузка классов
if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r") as f:
        CLASSES = json.load(f)
else:
    CLASSES = ["guitar_acoustic", "keyboard", "violin"]

# Загружаем ONNX-модель
sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

def softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()

def predict_pil(pil_img: Image.Image):
    x = preprocess_image_pil(pil_img).astype(np.float32)     # (1,3,224,224)
    logits = sess.run(["logits"], {"input": x})[0][0]        # (num_classes,)
    probs = softmax(logits)
    return {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}

# ---------- UI ----------
st.set_page_config(page_title="Musical Instruments Classifier (CPU • ONNX • Streamlit)", layout="centered")
st.title("Musical Instruments Classifier (CPU • ONNX • Streamlit)")
st.caption("Классы: " + ", ".join(CLASSES))

uploaded = st.file_uploader("Загрузите изображение (jpg/png/webp/avif ...)", type=None)

if uploaded is not None:
    # читаем через PIL (Streamlit даёт BytesIO)
    try:
        pil = Image.open(uploaded)
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        st.image(pil, caption="Входное изображение", use_column_width=True)

        with st.spinner("Инференс..."):
            probs = predict_pil(pil)

        # сортировка по вероятности
        items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        st.subheader("Результаты")
        for cls, p in items:
            st.write(f"**{cls}**: {p:.4f}")

        # маленькая диаграмма
        try:
            import pandas as pd
            import altair as alt
            df = pd.DataFrame({"class": [k for k, _ in items], "prob": [v for _, v in items]})
            chart = alt.Chart(df).mark_bar().encode(x="class", y="prob")
            st.altair_chart(chart, use_container_width=True)
        except Exception:
            pass

    except Exception as e:
        st.error(f"Не удалось прочитать изображение: {e}")

st.divider()
st.caption("ONNX: " + os.path.basename(ONNX_PATH))
