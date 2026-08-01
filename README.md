<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d9488,50:0891b2,100:2563eb&height=180&section=header&text=Emotion%20Recognition%20CNN&fontSize=44&fontAlignY=38&animation=fadeIn&desc=Facial%20emotion%20recognition%20·%20TensorFlow%20+%20OpenCV%20+%20CUDA&descAlignY=60&descSize=16&fontColor=ffffff"/>

## Overview

My professor said Google Colab was "the easy way" to run TensorFlow. I took that as a challenge.

Instead of using Colab, I configured a full **local deep learning environment from scratch** — CUDA 12.5 + cuDNN 9.3 + WSL2 + Anaconda — documented step by step in a [31-page technical manual](docs/Manual%20de%20Usuario%20Tensorflow%20V3.pdf). The environment setup was the real challenge here, not the model architecture.

On top of that environment, I trained a CNN to recognize **7 facial emotions** in real time from a webcam feed:

**Angry · Disgust · Fear · Happy · Neutral · Sad · Surprise**

---

## Demo

Real-time inference running on a local webcam feed — the trained model detects the face and classifies the emotion live:

<div align="center">
<img src="docs/screenshots/demo-webcam.jpeg" alt="Emotion Recognition running live, detecting Neutral" width="600"/>
</div>

---

## Results

Trained for 25 epochs on FER2013:

| Metric                       | Value      |
| ---------------------------- | ---------- |
| Final validation accuracy    | **97.72%** |
| Final validation loss        | 0.083      |
| Training accuracy (epoch 25) | 92.03%     |

_(Validation accuracy above training accuracy across most epochs — consistent with dropout regularization working as intended, not a data leak: train/test split comes directly from the FER2013 source folders.)_

### Benchmark — local GPU vs CPU

Measured during environment setup, on a 10,000×10,000 matrix multiplication:

| Device            | Time         |
| ----------------- | ------------ |
| CPU               | 3.82 seconds |
| GPU (RTX 3050 Ti) | 0.07 seconds |
| **Speedup**       | **~44x**     |

---

## Model Architecture

```
Input: 48×48 grayscale image

Conv2D(64)  → MaxPooling2D
Conv2D(128) → MaxPooling2D
Conv2D(256) → MaxPooling2D
Flatten
Dense(512) + Dropout(0.5)
Output: Dense(7, softmax)
```

Trained model saved as `emotion_recognition_model.h5`.

---

## Tech Stack

<div align="center">

[![Python](https://img.shields.io/badge/Python-3776ab?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-ff6f00?style=flat-square&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-d00000?style=flat-square&logo=keras&logoColor=white)](https://keras.io)
[![OpenCV](https://img.shields.io/badge/OpenCV-5c3ee8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-f37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org)
[![Anaconda](https://img.shields.io/badge/Anaconda-44a833?style=flat-square&logo=anaconda&logoColor=white)](https://anaconda.org)
[![Linux](https://img.shields.io/badge/WSL2%20Ubuntu-e95420?style=flat-square&logo=linux&logoColor=white)](https://ubuntu.com/wsl)

</div>

---

## Dataset

**FER2013** — Facial Expression Recognition 2013
Source: [Kaggle — msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)

- ~35,000 grayscale images, 48×48px
- 7 emotion categories
- Split: train / test

Download and extract to `data/` (gitignored — dataset is not tracked in this repo):

```
data/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    └── ...
```

---

## Project Structure

```
Emotion-Recognition-CNN/
├── notebooks/
│   ├── emotion_recognition.ipynb    # Main project — CNN training + live webcam inference
│   ├── mnist_classification.ipynb   # MNIST digit recognition (practice)
│   └── tensorflow_basics.ipynb      # TensorFlow fundamentals: tensors, variables, GradientTape
├── docs/
│   ├── Manual de Usuario Tensorflow V3.pdf   # 31-page local GPU environment setup manual
│   └── screenshots/
│       └── demo-webcam.jpeg
├── data/                            # FER2013 dataset (gitignored, download separately)
├── emotion_recognition_model.h5     # Trained model weights
├── requirements.txt
└── README.md
```

---

## Local Setup

### 1. Clone and set up the environment

```bash
git clone https://github.com/JoshTVR/Emotion-Recognition-CNN.git
cd Emotion-Recognition-CNN

conda create -n emotion_cnn python=3.10
conda activate emotion_cnn
pip install -r requirements.txt
```

A local NVIDIA GPU with CUDA/cuDNN is recommended for training but not required — see [Environment](#environment) below for CPU/Colab alternatives.

### 2. Get the dataset

Download [FER2013 from Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) and extract it into `data/` (see [Dataset](#dataset) above).

### 3. Run

```bash
jupyter lab
```

Open `notebooks/emotion_recognition.ipynb` to retrain the model, or run the inference cells against the existing `emotion_recognition_model.h5` for live webcam detection.

---

## Environment

Trained locally on:

- TensorFlow 2.x
- Python 3.10
- NVIDIA GPU (CUDA 12.5 / cuDNN 9.3)
- WSL2 (Ubuntu) + Anaconda

No local GPU? Run the notebooks on [Google Colab](https://colab.research.google.com/) instead — import the notebook and run directly, no environment setup needed.

---

## License

[MIT](LICENSE) — free to use, modify, and learn from.

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2563eb,50:0891b2,100:0d9488&height=100&section=footer&animation=fadeIn"/>

</div>
