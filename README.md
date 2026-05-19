# Emotion Recognition CNN

Facial emotion recognition using a Convolutional Neural Network trained on the FER2013 dataset.

Recognizes 7 emotions: **Angry · Disgust · Fear · Happy · Neutral · Sad · Surprise**

---

## Origin

My professor said Google Colab was "the easy way" to run TensorFlow. I took that as a challenge.

Instead of using Colab, I configured a full local deep learning environment from scratch — CUDA 12.5 + cuDNN 9.3 + WSL2 + Anaconda — documented in a [31-page technical manual](docs/Manual%20de%20Usuario%20Tensorflow%20V3.pdf). This project was built and trained in that environment.

---

## Model Architecture

```
Input: 48×48 grayscale image

Conv2D(64)  → MaxPooling2D
Conv2D(128) → MaxPooling2D
Conv2D(256) → MaxPooling2D
Flatten
Dense + Dropout
Output: 7 classes (softmax)
```

The trained model is saved as `emotion_recognition_model.h5`.

---

## Dataset

**FER2013** — Facial Expression Recognition 2013  
Source: [Kaggle — msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)

- ~35,000 grayscale images, 48×48px
- 7 emotion categories
- Split: train / test

Download and extract to `data/` folder:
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

## Notebooks

| Notebook | Description |
|---|---|
| `notebooks/emotion_recognition.ipynb` | Main project — CNN training on FER2013 |
| `notebooks/mnist_classification.ipynb` | MNIST digit recognition with Keras |
| `notebooks/tensorflow_basics.ipynb` | TensorFlow fundamentals: tensors, variables, GradientTape |

---

## Environment

Trained locally on:
- TensorFlow 2.x
- Python 3.x
- NVIDIA GPU (CUDA 12.5 / cuDNN 9.3)
- WSL2 (Ubuntu) + Anaconda

To run notebooks without a local GPU setup, use [Google Colab](https://colab.research.google.com/) — import the notebook and run directly.

---

## Benchmark (local GPU vs CPU)

Measured during environment setup on matrix multiplication (10,000×10,000):

| Device | Time |
|---|---|
| CPU | 3.82 seconds |
| GPU (RTX 3050) | 0.07 seconds |
| **Speedup** | **~44x** |

---

## Author

**Joshua Hernandez** · [joshtvr.com](https://joshtvr.com) · [LinkedIn](https://linkedin.com/in/joshtvr)
