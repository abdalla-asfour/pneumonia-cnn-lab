"""Export the trained Keras CNN for the static (TensorFlow.js) Hugging Face Space.

Hugging Face Gradio Spaces on free CPU now require a PRO subscription, while
static Spaces are free. The static Space rebuilds the same architecture with
TensorFlow.js layers in the browser and loads these exact trained weights:

  space_static/manifest.json  layer names, weight shapes and offsets
  space_static/weights.bin    all weights as little-endian float32
  space_static/reference_predictions.json  Python predictions for the example
                                            images (used to check browser parity)

Usage:  python export_web_model.py
"""
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "pneumonia_cnn.keras"
OUT = ROOT / "space_static"


def preprocess(path):
    img = Image.open(path).convert("L").resize((128, 128), Image.BILINEAR)
    return (np.asarray(img, dtype=np.float32) / 255.0)[None, ..., None]


def main():
    model = keras.models.load_model(MODEL)
    OUT.mkdir(exist_ok=True)

    manifest, chunks, offset = [], [], 0
    for layer in model.layers:
        weights = layer.get_weights()
        if not weights:
            continue
        entry = {"name": layer.name, "class": layer.__class__.__name__, "weights": []}
        for w in weights:
            w = np.ascontiguousarray(w, dtype="<f4")
            entry["weights"].append({"shape": list(w.shape), "offset": offset, "size": int(w.size)})
            chunks.append(w.ravel())
            offset += w.size
        manifest.append(entry)

    np.concatenate(chunks).astype("<f4").tofile(OUT / "weights.bin")
    (OUT / "manifest.json").write_text(json.dumps(manifest))

    examples = OUT / "examples"
    examples.mkdir(exist_ok=True)
    ref = {}
    for src in sorted((ROOT / "app" / "examples").glob("*.jpeg")):
        shutil.copy(src, examples / src.name)
        ref[src.name] = float(model.predict(preprocess(src), verbose=0)[0, 0])
    (OUT / "reference_predictions.json").write_text(json.dumps(ref, indent=2))

    print(f"Exported {len(manifest)} layers, {offset:,} float32 values "
          f"({(OUT / 'weights.bin').stat().st_size / 1024**2:.2f} MB)")
    print("Python reference P(Pneumonia):", json.dumps(ref, indent=2))


if __name__ == "__main__":
    main()
