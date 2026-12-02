"""Gradio app: pneumonia classification from chest X-rays with a customized CNN.

Runs locally (`python app.py`) and on Hugging Face Spaces (Gradio SDK).
The preprocessing is identical to the training notebook:
grayscale -> 128x128 bilinear resize -> divide by 255.
"""
from __future__ import annotations

import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
from tensorflow import keras

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "pneumonia_cnn.keras"
IMG_SIZE = 128
CLASS_NAMES = ["Normal", "Pneumonia"]   # sigmoid output = P(Pneumonia)
ALLOWED_FORMATS = {"JPEG", "PNG"}        # JPG, JPEG and PNG files

model = keras.models.load_model(MODEL_PATH)

TITLE = "Pneumonia Classification from Chest X-ray Images"
DESCRIPTION = """
This application uses a **customized Convolutional Neural Network (CNN)**, built and trained from scratch
on a **limited chest X-ray dataset** (400 images), to classify an image as **Normal** or **Pneumonia**.

**How to use:** upload a chest X-ray (JPG, JPEG or PNG), check the preview, then click **Classify Image**.
Use **Clear** to upload another image.
"""
DISCLAIMER = """
> ⚠️ **Disclaimer:** This application is for **academic and research purposes only**.
> It is **not a medical diagnostic tool**, is not clinically validated, and must not be used to diagnose,
> treat or guide medical decisions. Do not upload images that contain private patient information.
"""


def preprocess_image(img: Image.Image) -> np.ndarray:
    """PIL image -> float32 array of shape (1, 128, 128, 1) in [0, 1]."""
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return (np.asarray(img, dtype=np.float32) / 255.0)[None, ..., None]


def predict(image_path: str | None):
    """Returns (predicted category, class probabilities, status message)."""
    if not image_path:
        return "Please upload an image first.", None, ""
    try:
        with Image.open(image_path) as img:
            if img.format not in ALLOWED_FORMATS:
                return (f"Unsupported format ({img.format}). Please upload a JPG, JPEG or PNG image.",
                        None, "")
            x = preprocess_image(img)
    except Exception as exc:  # unreadable / corrupted file
        return f"The file could not be read as an image ({exc}).", None, ""

    t0 = time.perf_counter()
    p_pneumonia = float(model(x, training=False).numpy()[0, 0])
    ms = (time.perf_counter() - t0) * 1000

    probs = {"Normal": 1.0 - p_pneumonia, "Pneumonia": p_pneumonia}
    label = CLASS_NAMES[int(p_pneumonia >= 0.5)]
    status = f"Model output P(Pneumonia) = {p_pneumonia:.4f} · threshold 0.5 · inference {ms:.1f} ms"
    return f"Prediction: {label}", probs, status


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}")
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Chest X-ray (JPG, JPEG or PNG) – preview", type="filepath",
                             image_mode=None, sources=["upload"], height=360)
            with gr.Row():
                classify_btn = gr.Button("Classify Image", variant="primary")
                clear_btn = gr.Button("Clear")
        with gr.Column():
            prediction = gr.Textbox(label="Predicted category", interactive=False)
            probabilities = gr.Label(label="Class-wise probability scores", num_top_classes=2)
            status = gr.Markdown()

    examples_dir = HERE / "examples"
    if examples_dir.exists():
        gr.Examples(sorted(str(p) for p in examples_dir.glob("*.jp*g")), inputs=image,
                    label="Example test images (not used in training)")

    gr.Markdown(DISCLAIMER)

    classify_btn.click(predict, inputs=image, outputs=[prediction, probabilities, status])
    clear_btn.click(lambda: (None, "", None, ""), outputs=[image, prediction, probabilities, status])

if __name__ == "__main__":
    demo.launch()
