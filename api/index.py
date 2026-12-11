import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, render_template

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_PATH = os.path.join(BASE_DIR, "weights", "tomato_cnn_weights.pth")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=TEMPLATES_DIR)

CLASS_NAMES = ["Tomato___Early_blight", "Tomato___Late_blight"]
DEVICE = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def build_model(num_classes=2):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

_model = None

def get_model():
    global _model
    if _model is None:
        m = build_model(num_classes=len(CLASS_NAMES))
        state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        m.load_state_dict(state_dict)
        m.to(DEVICE)
        m.eval()
        _model = m
    return _model

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if not file or file.filename == "":
        return render_template("index.html", prediction="Please choose an image", confidence=0)

    img = Image.open(file.stream).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    model = get_model()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        idx = int(torch.argmax(probs).item())
        conf = float(probs[idx].item()) * 100.0

    return render_template(
        "index.html",
        prediction=CLASS_NAMES[idx],
        confidence=round(conf, 2)
    )
