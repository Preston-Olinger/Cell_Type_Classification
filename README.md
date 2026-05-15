# Cell Type Classification with CNNs

Computer vision project for classifying microscopy cell images using convolutional neural networks.

This repository is currently an early-stage scaffold for a biomedical image classification pipeline. The goal is to build a CNN-based model that can identify cell types or cell lines from microscopy images.

---

## Project Goals

- Build an image classification pipeline for microscopy data
- Train a baseline CNN model
- Compare custom CNNs with transfer learning models
- Evaluate classification accuracy, confusion matrix, and per-class performance
- Package the model into a simple prediction interface

---

## Planned Tech Stack

- Python
- PyTorch or TensorFlow/Keras
- NumPy / Pandas
- Matplotlib / Seaborn
- Scikit-learn
- Streamlit

---

## Planned Repository Structure

```bash
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── model.py
│   └── predict.py
├── app/
│   └── dashboard.py
├── requirements.txt
├── README.md
└── LICENSE


*AI Citation: OpenAI ChatGPT 5.4 and Claude Sonnet 4.6 were used in this project
