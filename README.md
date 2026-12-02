# Pneumonia Classification Using a Customized CNN

**Lab Assignment 1 – DL3: Human Disease Classification Using a Customized CNN with Limited Medical Image Data**

A convolutional neural network built from scratch (no pre-trained model) classifies chest X-rays as
**Normal** or **Pneumonia**. It is trained on a limited, balanced set of 400 images and served through a
Gradio web app, and deployed on Hugging Face Spaces.

**🔗 Live demo:** https://huggingface.co/spaces/abdalla-asfour/pneumonia-cnn-lab

> **Disclaimer:** academic and research use only. The model is not clinically validated and must not be
> used to diagnose, treat or guide medical decisions.

## Results (independent test set, 60 images, Pneumonia = positive class)

| Metric | Value |
|---|---|
| Accuracy | **0.850** |
| Precision | 0.839 |
| Recall / Sensitivity | **0.867** |
| Specificity | 0.833 |
| F1-score | 0.853 |
| ROC-AUC | 0.956 |
| Confusion matrix | TP 26 · TN 25 · FP 5 · FN 4 |
| Test loss / best validation loss / final training loss | 0.323 / 0.338 / 0.299 |
| Training time | 15.4 s (10 epochs, best epoch 8) |
| Model size | 16.4 MB (`.keras`), 4,287,905 parameters |
| Inference time | 4.2 ms per image (model only) + 3.4 ms preprocessing |

Inference time: batch size 1, `model(x, training=False)`, 10 warm-up and 100 timed calls with
`time.perf_counter()`. Hardware: Apple M4 CPU, macOS, TensorFlow 2.19.1. All numbers come from
`results/metrics.json`, written by the notebook.

![Training curves](results/figures/training_curves.png)
![Confusion matrix](results/figures/confusion_matrix_test.png)

## Dataset

* **Source:** Chest X-Ray Images (Pneumonia), Kermany, Zhang & Goldbaum (2018), Mendeley Data,
  doi:10.17632/rscbjbr9sj.2, **CC BY 4.0**. This is the same data as the Kaggle dataset
  `paultimothymooney/chest-xray-pneumonia`. It is read from the Hugging Face mirror
  `hf-vision/chest-xray-pneumonia`, so no Kaggle login is needed.
* **Limited subset:** 400 images (200 Normal, 200 Pneumonia), drawn from the original Kaggle test folder.
* **Split:** 70 / 15 / 15, giving 280 / 60 / 60 images (balanced in every split).
* **Patient-level separation:** a patient ID is parsed from each file name (`person23_bacteria_102` → `person23`,
  `IM-0001-0001` → `IM-0001`). Whole patients are assigned to one split (203 / 51 / 44 patients), and a check
  confirms that no patient appears in two splits.
* The split is made **before** augmentation, and augmentation is applied to the training set only.

## Model: customized CNN

| Layer | Configuration |
|---|---|
| Input | 128 × 128 × 1 (grayscale, scaled to [0, 1]) |
| Conv block 1 | Conv 32 × 3×3 → BatchNorm → ReLU → MaxPool 2×2 |
| Conv block 2 | Conv 64 × 3×3 → BatchNorm → ReLU → MaxPool 2×2 |
| Conv block 3 | Conv 128 × 3×3 → BatchNorm → ReLU → MaxPool 2×2 |
| Flatten | 32,768 features |
| Dropout | 0.5 |
| Dense | 128, ReLU, L2 1e-4 |
| Output | 1, Sigmoid → P(Pneumonia) |

Training setup: Adam (learning rate 0.001), binary cross-entropy, batch size 16, 10 epochs. The checkpoint
with the lowest validation loss is kept, with early stopping and learning-rate reduction on plateau.
Augmentation uses small rotations, zoom, translation and contrast changes (no flips).

**Changes from the suggested architecture:**

* BatchNorm was added after each convolution.
* BatchNorm momentum is 0.9. With the Keras default of 0.99, the running statistics did not converge with
  only 18 batches per epoch, and validation accuracy stayed at 50%.
* L2 regularization was added on the dense layer.

## Project structure

```
├── Pneumonia_CNN_Lab.ipynb   # full lab: data, preprocessing, augmentation, CNN, training, evaluation, efficiency
├── prepare_data.py           # builds the 400-image balanced subset with a patient-level 70/15/15 split
├── data/subset/split.csv     # file name, class, patient and split of every image
├── models/pneumonia_cnn.keras
├── results/
│   ├── metrics.json          # all test metrics + training time, model size, inference time
│   ├── history.csv           # per-epoch training/validation loss and accuracy
│   └── figures/              # sample images, augmentation, curves, confusion matrix, errors
├── export_web_model.py       # exports the trained weights for the browser (static Space)
├── space_static/             # deployed Hugging Face Space (static, TensorFlow.js)
├── app/                      # Gradio app (runs locally; Gradio Spaces need HF PRO)
│   ├── app.py
│   ├── pneumonia_cnn.keras
│   ├── requirements.txt
│   ├── README.md             # Space configuration
│   └── examples/             # 4 test images (not used in training)
└── requirements.txt
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python prepare_data.py                      # downloads data (78 MB) and builds data/subset
jupyter nbconvert --to notebook --execute --inplace Pneumonia_CNN_Lab.ipynb
python app/app.py                           # http://localhost:7860
```

**Google Colab:** upload the project folder (or clone the repository), run
`!pip install -q -r requirements.txt` and `!python prepare_data.py`, then run the notebook cells.

## Web application

The app meets every functional requirement in section 8.1 of the lab sheet:

* project title and description
* JPG/JPEG/PNG upload with image preview
* **Classify Image** button
* predicted category and class-wise probabilities
* **Clear** button
* academic-use disclaimer

Other image formats are rejected with a message.

## Deployment

* **Deployed (public URL):** https://huggingface.co/spaces/abdalla-asfour/pneumonia-cnn-lab
* Hugging Face now requires a PRO subscription for Gradio and Docker Spaces on free CPU hardware (`402 Payment Required` when creating the Space). Static Spaces are free.
* The deployed app is therefore a **static Space**. `export_web_model.py` writes the trained Keras weights to `weights.bin` and `manifest.json`. `space_static/app.js` rebuilds the same CNN with TensorFlow.js layers and loads those weights.
* The browser reproduces the Python preprocessing exactly: PIL grayscale, then PIL BILINEAR resize with antialiasing, then division by 255. On the four example test images, browser and Python predictions agree to within about 3e-6.
* The Gradio app (`app/app.py`) meets the same requirements and runs locally with `python app/app.py`.

## Limitations

* With only 60 test images, each error changes accuracy by about 1.7 percentage points, so the metrics are
  uncertain.
* All images come from paediatric patients at one hospital, so performance on other populations or
  X-ray machines is unknown.
* In screening, sensitivity matters most. Lowering the 0.5 threshold would catch more pneumonia cases but
  produce more false alarms.
