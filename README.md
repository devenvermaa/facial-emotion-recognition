# 😊 Facial Emotion Recognition System

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat&logo=tensorflow)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=flat&logo=opencv)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat)

A real-time facial emotion detection system built with a custom CNN trained 
from scratch on the FER-2013 dataset, with live webcam inference using OpenCV.

> 📸 **Demo:** *(Add a GIF of webcam demo here — highly recommended)*

---

## 🧠 Overview

This project detects **7 emotions** (Angry, Disgust, Fear, Happy, Neutral, 
Sad, Surprise) from live webcam video using:
- A **custom CNN** trained from scratch (no transfer learning)
- **OpenCV Haar Cascades** for real-time face detection
- End-to-end pipeline from raw dataset → trained model → live webcam demo

---

## 🛠️ Tech Stack

| Component        | Technology                        |
|-----------------|-----------------------------------|
| Model Training  | TensorFlow / Keras                |
| Face Detection  | OpenCV (Haar Cascade Classifier)  |
| Inference       | Python + OpenCV webcam pipeline   |
| Training Env    | Google Colab (T4 GPU)             |
| Dataset         | FER-2013 (Kaggle)                 |

---

## 📊 Dataset

**FER-2013** — 35,887 grayscale 48×48 images across 7 emotion classes.  
- Highly imbalanced (Happy >> Disgust)  
- Known to be one of the most challenging open emotion datasets  
- Sourced from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)

---

## 🏗️ Model Architecture
