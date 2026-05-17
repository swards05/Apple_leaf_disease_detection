# 🍃 Apple Leaf Disease Diagnosis System

## 📌 Overview

This project presents a Context-Aware Apple Leaf Disease Diagnosis Framework using a hybrid CNN–Transformer architecture. The system combines RFCA-ResNet, Vision Transformer (ViT-B16), and Cross-Attention Fusion for accurate multiclass apple leaf disease classification.

The framework integrates:

* Explainable AI using Grad-CAM
* Affected-area based severity estimation
* Context-aware disease analysis
* Interactive Streamlit deployment

---

## 🚀 Features

* 9-class apple leaf disease classification
* Hybrid CNN–Transformer fusion model
* Cross-Attention feature fusion
* Grad-CAM explainability visualization
* Affected lesion area estimation
* Context-aware severity analysis
* Real-time Streamlit deployment

---

## 🧠 Disease Classes

1. Alternaria leaf spot
2. Brown spot
3. Frogeye leaf spot
4. Grey spot
5. Healthy
6. Mosaic
7. Powdery mildew
8. Rust
9. Scab

---

## 🏗️ Model Architecture

### RFCA-ResNet

* Local lesion feature extraction
* Channel attention
* Spatial attention
* Residual learning

### Vision Transformer (ViT-B16)

* Global contextual feature extraction
* Self-attention learning
* Patch-based representation learning

### Cross-Attention Fusion

* Combines local and global disease representations
* Enhances disease understanding

---

## 📊 Performance

| Model              | Accuracy |
| ------------------ | -------- |
| RFCA-ResNet        | 96.65%   |
| Vision Transformer | 98.00%   |
| Fusion Model       | 96.75%   |

---

## 🔥 Explainable AI

Grad-CAM visualization is used to:

* highlight lesion regions
* improve model interpretability
* support trustworthy prediction analysis

---

## 🩺 Context-Aware Severity Estimation

The framework estimates:

* affected lesion area
* severity levels:

  * Mild
  * Moderate
  * Severe

based on Grad-CAM lesion localization.

---

## 💻 Technologies Used

* Python
* PyTorch
* Streamlit
* OpenCV
* NumPy
* Pandas
* Vision Transformer (ViT)
* Grad-CAM

---

## 🚀 Streamlit Deployment

Run the application:

```bash
streamlit run app.py
```

---

## 📂 Project Structure

```text
apple_leaf_project/
│
├── app.py
├── README.md
├── requirements.txt
├── models/
│   └── fusion_model_best.pth
└── notebooks/
```

---

## 📌 Research Contributions

* RFCA attention-based CNN
* Vision Transformer global learning
* Cross-Attention CNN–Transformer Fusion
* Explainable AI integration
* Context-aware disease severity analysis
* Interactive real-time deployment

---
