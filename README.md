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
```
Input (48x48x1)
│
├── Conv Block 1: Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
├── Conv Block 2: Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
├── Conv Block 3: Conv2D(256) → BatchNorm → MaxPool → Dropout(0.25)
│
├── Flatten
├── Dense(256) → Dropout(0.5)
└── Dense(7, softmax)

Total Parameters: ~2.75M
```


---

## 📈 Results

| Metric              | Value              |
|--------------------|--------------------|
| Validation Accuracy | ~61–63%           |
| Training Epochs     | 15                |
| Training Time       | ~40 min (Colab T4)|

> **Context:** FER-2013 is a notoriously difficult benchmark — even 
> state-of-the-art models cap around 73–75%. A scratch-built CNN achieving 
> 61–63% without transfer learning or ensemble methods is a strong baseline.

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/devenvermaa/facial-emotion-recognition
cd facial-emotion-recognition

# 2. Install dependencies
pip install tensorflow opencv-python numpy

# 3. Run webcam demo
python webcam_demo.py
# Press Q to quit
```

---

## 📁 Project Structure

```
├── emotion_model_training.ipynb   # Full training pipeline (Colab)
├── webcam_demo.py                 # Real-time webcam inference
├── best_model.h5                  # Trained model weights
└── README.md
```

---

## 🔮 Future Improvements

- [ ] Use transfer learning (VGGFace / MobileNet) to push accuracy above 70%
- [ ] Add data augmentation to handle class imbalance (Disgust has very few samples)
- [ ] Deploy as a Flask web app with webcam stream via browser
- [ ] Experiment with attention mechanisms for better feature focus

---

## 👤 Author

**Devendra Verma**  
[GitHub](https://github.com/devenvermaa) | 
[LinkedIn](https://linkedin.com/in/your-profile) | 
devenverma145@gmail.com
