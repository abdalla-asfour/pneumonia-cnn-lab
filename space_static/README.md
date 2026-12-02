---
title: Pneumonia Classification Custom CNN
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: mit
short_description: Customized CNN classifies chest X-rays as Normal/Pneumonia
---

# Pneumonia Classification from Chest X-ray Images – Customized CNN

Upload a chest X-ray (JPG, JPEG or PNG) and the app predicts **Normal** or **Pneumonia** with class-wise
probabilities. The CNN was built and trained from scratch in TensorFlow/Keras on a limited, balanced subset of
400 images from the Chest X-Ray Images (Pneumonia) dataset (Kermany et al., 2018, CC BY 4.0). The data was
split 70/15/15 at patient level.

The trained Keras weights run in the browser with TensorFlow.js. This is a static Space, because Gradio Spaces
on free CPU hardware require a PRO subscription. The browser uses the same preprocessing as Python: PIL
grayscale, PIL bilinear resize to 128×128, then division by 255.

Independent test set (60 images): accuracy 0.850, precision 0.839, recall 0.867, specificity 0.833, F1 0.853,
ROC-AUC 0.956.

Code, notebook and Gradio version: https://github.com/abdalla-asfour/pneumonia-cnn-lab

**Disclaimer:** academic and research use only. Not a medical diagnostic tool.
