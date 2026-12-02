---
title: Pneumonia Classification Custom CNN
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Customized CNN classifies chest X-rays as Normal/Pneumonia
---

# Pneumonia Classification from Chest X-ray Images – Customized CNN

Upload a chest X-ray (JPG, JPEG or PNG) and the app predicts **Normal** or **Pneumonia** with
class-wise probabilities. The model is a customized CNN trained from scratch (no pre-trained network)
on a limited, balanced subset of 400 images of the Chest X-Ray Images (Pneumonia) dataset
(Kermany et al., 2018, CC BY 4.0), split 70/15/15 at patient level.

Test set (60 unseen images): accuracy 0.850, precision 0.839, recall 0.867, specificity 0.833,
F1 0.853, ROC-AUC 0.956.

**Disclaimer:** academic and research use only. Not a medical diagnostic tool.
