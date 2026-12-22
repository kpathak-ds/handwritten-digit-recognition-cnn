---
title: Handwritten Digit Classifier
emoji: 🔢
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.46.1
python_version: 3.11
app_file: app.py
pinned: false
---

# Handwritten Digit Recognition System (CNN + EasyOCR)

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://handwritten-digit-recognition-cnn-kanhaiyapathak.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.14-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

An interactive, multi-mode **Handwritten Digit Recognition** web application built with **TensorFlow (CNN)**, **OpenCV**, **EasyOCR**, and **Streamlit**. Supports single-digit classification from an interactive drawing canvas, uploaded images, live webcam, and video streams, plus multi-digit OCR detection.

**Live Production App:** https://handwritten-digit-recognition-cnn-kanhaiyapathak.streamlit.app

---

## Key Features & Modes

- **Overview Dashboard**: Interactive summary of the MNIST dataset, CNN architecture, training setup, and evaluation metrics.
- **Upload Image**: Upload PNG/JPG digit images for instant OpenCV preprocessing and CNN classification with confidence breakdown across digits `0–9`.
- **Live Camera**: Capture digits directly from your webcam for real-time prediction.
- **Video Stream**: Frame-by-frame digit recognition on uploaded video clips.
- **Draw Canvas**: Freehand interactive canvas (`streamlit-drawable-canvas`) with live bounding-box preprocessing and instant inference.
- **Multi-Digit OCR**: Detect and read multi-digit sequences using **EasyOCR** + PyTorch.
- **Light & Dark Theme**: Built-in theme switcher in the sidebar.

---

## How It Works

1. **Input Acquisition**: Accepts input from the drawing canvas, uploaded image, webcam snapshot, or video frame.
2. **OpenCV Preprocessing**: Converts the input to grayscale, applies noise reduction/thresholding, normalizes pixel intensities to `[0, 1]`, and resizes to `28 × 28 × 1` (for CNN single-digit mode).
3. **CNN Inference (`models/digit_model.h5`)**:
   - `Conv2D(32, 3×3, ReLU)` → `MaxPooling2D(2×2)`
   - `Conv2D(64, 3×3, ReLU)` → `MaxPooling2D(2×2)`
   - `Flatten` → `Dense(128, ReLU)` → `Dense(10, Softmax)`
   - Trained on **MNIST** with `ImageDataGenerator` augmentation (rotation, zoom, width/height shifts) for 10 epochs using Adam optimizer.
4. **Confidence Visualization**: Displays the predicted digit, confidence score, and full `0–9` softmax probability distribution chart.
5. **Multi-Digit Fallback / OCR**: Uses `easyocr.Reader` for multi-digit detection and bounding-box extraction.

---

## Tech Stack

- **Frontend / App**: Streamlit (`1.46.1`), `streamlit-drawable-canvas`
- **Deep Learning**: TensorFlow CPU (`2.14.0`), Keras, PyTorch CPU (`2.2.0+cpu`)
- **Computer Vision & OCR**: OpenCV (`opencv-python-headless`), EasyOCR, Pillow
- **Data & Numerics**: NumPy (`1.26.4`), Pandas, Scikit-learn

---

## Project Structure

```text
handwritten-digit-recognition-cnn/
├── app.py              # Main Streamlit application & UI modes
├── train.py            # CNN model definition, MNIST training & evaluation
├── requirements.txt    # Python dependencies (CPU-optimized for cloud deploy)
├── runtime.txt         # Python runtime version
└── README.md           # Project documentation
```

---

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/kpathak-ds/handwritten-digit-recognition-cnn.git
cd handwritten-digit-recognition-cnn
```

### 2. Create a virtual environment & install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. (Optional) Train the CNN model

```bash
python train.py
```

This trains the CNN on MNIST, saves the model to `models/digit_model.h5`, and writes `outputs/accuracy_plot.png`.

### 4. Launch the Streamlit app

```bash
streamlit run app.py
```

---

## Author

**Kanhaiya Pathak**  
- Portfolio: https://kanhaiya-pathak-portfolio.vercel.app  
- GitHub: https://github.com/kpathak-ds  
- LinkedIn: https://www.linkedin.com/in/contactkanhaiyapathak/
