# app/app.py
import os
import json
import sys

# --- чтобы работал импорт experiments при запуске как "python app/app.py"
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

import gradio as gr
import onnxruntime as ort
import numpy as np
from PIL import Image

from experiments.onnx_infer_utils import preprocess_image_pil


# Пути к модели и списку классов (можно переопределить переменными окружения)
CLASSES_PATH = os.environ.get("CLASSES_PATH", os.path.join(PROJECT_ROOT, "models", "classes.json"))
ONNX_PATH = os.environ.get("ONNX_PATH", os.path.join(PROJECT_ROOT, "models", "mobilenetv3_small_100.onnx"))

# Загружаем классы
if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r") as f:
        CLASSES = json.load(f)
else:
    # запасной вариант (алфавит для наших классов)
    CLASSES = ["guitar_acoustic", "keyboard", "violin"]

# Загружаем ONNX-сессию
sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

def softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()

def predict(image: Image.Image):
    """
    Принимает PIL.Image (из Gradio), применяет ту же предобработку,
    что в инференсе/валидации, возвращает вероятности по классам.
    """
    x = preprocess_image_pil(image).astype(np.float32)  # (1,3,224,224)
    logits = sess.run(["logits"], {"input": x})[0][0]   # (num_classes,)
    probs = softmax(logits)
    return {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=len(CLASSES)),
    title="Musical Instruments Classifier (CPU • ONNX • Gradio)",
    description="Классы: " + ", ".join(CLASSES)
)

if __name__ == "__main__":
    # Хост/порт можно переопределить переменными окружения HOST/PORT
    demo.launch(
        server_name=os.getenv("HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        share=False
    )
