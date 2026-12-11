import os
from io import BytesIO
from flask import Flask, request, jsonify, render_template
import numpy as np
from PIL import Image
import onnxruntime as ort

app = Flask(__name__, template_folder="../templates", static_folder="../static")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX_PATH = os.path.join(BASE_DIR, "tomato_cnn.onnx")

CLASS_NAMES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
]

IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name


def preprocess_image(file_storage) -> np.ndarray:
    img = Image.open(BytesIO(file_storage.read())).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, 224, 224)
    return (arr - MEAN) / STD


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


@app.route("/")
def index():
    try:
        return render_template("index.html")
    except Exception:
        return "Tomato Disease Detection API is running."


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file") or request.files.get("image")
    if file is None:
        return jsonify({"error": "No image file provided."}), 400

    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    try:
        x = preprocess_image(file)
        logits = session.run([output_name], {input_name: x})[0]
        probs = softmax(logits)[0]

        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx] * 100.0)

        return jsonify({
            "prediction": CLASS_NAMES[pred_idx],
            "confidence": round(confidence, 2),
            "probabilities": {
                CLASS_NAMES[i]: round(float(probs[i] * 100.0), 2)
                for i in range(len(CLASS_NAMES))
            },
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
