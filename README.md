# Facial Emotion Recognition System

A real-time facial emotion detection system built with a Convolutional Neural Network (CNN), trained on the FER-2013 dataset.

## Overview
This project detects 7 emotions (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise) from live webcam video using a custom CNN trained from scratch, combined with OpenCV for real-time face detection.

## Tech Stack
- TensorFlow / Keras (CNN model)
- OpenCV (face detection + webcam capture)
- Python

## Dataset
FER-2013 (35,887 grayscale 48x48 images, 7 emotion classes) — sourced from Kaggle.

## Model Architecture
- 3 convolutional blocks (Conv2D + BatchNorm + MaxPooling + Dropout)
- Dense layers with dropout for classification
- ~2.75M parameters

## Results
- Validation accuracy: ~61-63%
- Trained for 15 epochs on Google Colab (T4 GPU)

## How to Run
1. Clone this repo
2. Install dependencies: `pip install tensorflow opencv-python numpy`
3. Run: `python webcam_demo.py`
4. Press Q to quit

## Files
- `emotion_model_training.ipynb` — Colab notebook with full training pipeline
- `webcam_demo.py` — real-time webcam emotion detection script
- `best_model.h5` — trained model weights