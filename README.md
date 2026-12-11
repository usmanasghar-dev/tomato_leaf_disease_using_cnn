# TomatoGuard AI — Tomato Leaf Disease Classification

This repository implements and deploys a custom Convolutional Neural Network (`TomatoCNN`) in PyTorch for classifying tomato leaf images into **Early Blight** (`Tomato___Early_blight`) and **Late Blight** (`Tomato___Late_blight`), exported to **ONNX** (`tomato_cnn.onnx`) and served via **Flask** on **Vercel** serverless infrastructure[cite: 1, 3, 4].

- **Author:** Muhammad Usman Asghar (M Usman Asghar) — Roll No: `235`
- **Repository:** `https://github.com/usmanasghar-dev/tomato_leaf_disease_using_cnn`[cite: 3, 4]
- **Dataset:** https://drive.google.com/drive/folders/1-x8vfRKXtJnwJWBWY_t7MNkAN8a4Zl99?usp=sharing
- **Live Demo (Vercel):** https://tomato-leaf-disease-using-cnn-jhf1.vercel.app/

## Project Structure

- `api/index.py` — Flask web server and ONNX Runtime inference pipeline (`/predict` endpoint returning prediction, confidence, and class probabilities).
- `templates/index.html` — Modern dark-emerald diagnostic UI (`TomatoGuard AI`) with drag-and-drop upload, live preview with scan animation, probability bars, and care guidance.
- `tomato_cnn.onnx` — Exported ONNX graph (`opset_version=17`, `dynamo=False`) used for fast, lightweight CPU inference[cite: 4].
- `tomato_cnn_weights.pth` — Saved PyTorch checkpoint from Google Colab training (`12` epochs)[cite: 1, 4].
- `requirements.txt` — Minimal runtime dependencies (`flask`, `pillow`, `numpy`, `onnxruntime`)[cite: 3, 4].
- `vercel.json` — Vercel serverless function configuration (`maxDuration: 30`)[cite: 4].

## Dataset, Architecture & Deployment Summary

- **Dataset & Preprocessing:** `2,000` tomato leaf images across `Tomato___Early_blight` and `Tomato___Late_blight` resized to `224x224` and normalized with ImageNet mean (`[0.485, 0.456, 0.406]`) and std (`[0.229, 0.224, 0.225]`), with training augmentation (random horizontal flips and rotations)[cite: 1].
- **Model Architecture (`TomatoCNN`):** Three `Conv2d` blocks (`32`, `64`, `128` channels) with `BatchNorm2d`, `ReLU`, and `MaxPool2d`, followed by `AdaptiveAvgPool2d((4, 4))`, `Flatten`, `Linear(2048, 128)` with `ReLU` and `Dropout(0.3)`, and a final classification layer.
- **Overcoming Serverless Bundle Limits:** Full PyTorch packages exceeded serverless size limits (`843 MB`), so exporting to `tomato_cnn.onnx` and running inference via `onnxruntime` kept the deployment compact and responsive[cite: 3, 4].

## Training & Inference Configuration

Evaluated / configured across training and serverless inference:

| Stage / Component | Configuration / Details | Notes / Status |
| :--- | :--- | :--- |
| **Dataset Split & Input** | `2,000` images, `224x224` RGB, ImageNet norm | `Tomato___Early_blight` vs. `Tomato___Late_blight`[cite: 1] |
| **Model (`TomatoCNN`)** | 3 Conv+BN+ReLU+Pool blocks + `AdaptiveAvgPool2d((4,4))` | Prevents feature-map shape mismatch |
| **Export Format** | `tomato_cnn.onnx` (`opset_version=17`, `dynamo=False`) | Exported from `tomato_cnn_weights.pth`[cite: 4] |
| **Runtime & Deployment** | Flask + `onnxruntime` + `Pillow` + `NumPy` on Vercel | `maxDuration: 30` in `vercel.json`[cite: 3, 4] |

## Error Analysis & Practical Notes

- **Lighting & Leaf Framing:** Single-leaf close-up photos in clear, even lighting produce cleaner probability separation than cluttered backgrounds or overlapping foliage.
- **Disease Differentiation:** Both Early Blight and Late Blight cause leaf lesions, so reviewing both probability bars alongside symptom context (concentric target-like spots vs. rapid dark/water-soaked spreading patches) helps verify borderline cases.
- **Cold Start & Timeout:** Setting `maxDuration: 30` in `vercel.json` and keeping `requirements.txt` free of heavy GPU/PyTorch binaries avoids serverless cold-start timeouts[cite: 3, 4].

## How to Run / Reproduce

1. **Train & Export in Google Colab:** Train `TomatoCNN` on the tomato blight dataset, save `tomato_cnn_weights.pth`, and export `tomato_cnn.onnx` (`opset_version=17`, `dynamo=False`)[cite: 1, 4].
2. **Update Repository:** Add `tomato_cnn.onnx`, `requirements.txt`, `api/index.py`, `templates/index.html`, and `vercel.json` to the GitHub repository[cite: 3, 4].
3. **Deploy on Vercel:** Connect or redeploy `tomato_leaf_disease_using_cnn` on Vercel and test image uploads through `/` and `/predict`[cite: 3, 4].
