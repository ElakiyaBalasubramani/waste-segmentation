# ♻️ Waste Classification & Decomposition Prediction App

An AI-powered web app built with **YOLOv8** and **Streamlit** to classify waste images into categories and predict decomposition information.

## 🚀 Features
- Upload any waste image (JPG, PNG)
- Classifies into 9 categories:
  - Biodegradable
  - Cardboard
  - Glass
  - Gloves
  - Masks
  - Medicines
  - Metal
  - Paper
  - Plastic
- Displays:
  - Waste type (Biodegradable / Non-biodegradable)
  - Confidence score
  - Estimated decomposition time

## 🧠 Model
Trained using **Ultralytics YOLOv8** on a labeled waste dataset.
Model file: `best.pt`

## 🧰 Requirements
Install dependencies using:
```bash
pip install streamlit ultralytics pillow
