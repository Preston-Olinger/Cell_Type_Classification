# Cell Type Classification with CNNs

Computer vision project for classifying microscopy cell images using convolutional neural networks. Supports a custom CNN baseline and a pretrained ResNet-18 transfer learning model.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Add your labeled images (one subfolder per class)
# data/processed/
#   class_a/img1.jpg ...
#   class_b/img1.jpg ...

# Train
python src/train.py --data_dir data/processed --arch resnet --epochs 20

# Predict on a single image
python src/predict.py --image path/to/image.jpg

# Launch the Streamlit dashboard
streamlit run app/dashboard.py
```

---

## Features

- **Two model options** — lightweight custom CNN or pretrained ResNet-18 (transfer learning)
- **ImageFolder-compatible** — drop in any labeled image dataset; no code changes needed
- **Auto train/val/test split** with augmentation on training set
- **LR scheduling** — ReduceLROnPlateau for stable convergence
- **Streamlit dashboard** — upload an image, see predicted class + confidence bar chart
- **Training notebook** — full pipeline with confusion matrix and per-class report

---

## Repository Structure

```
├── data/
│   ├── raw/            # original images (git-ignored)
│   └── processed/      # ImageFolder layout: class_name/image.jpg
├── notebooks/
│   └── training.ipynb  # EDA, training loop, evaluation plots
├── src/
│   ├── model.py        # SimpleCNN and TransferResNet architectures
│   ├── preprocessing.py # DataLoader factory with augmentation
│   ├── train.py        # CLI training script
│   └── predict.py      # CLI inference script
├── app/
│   └── dashboard.py    # Streamlit UI
├── models/             # saved weights + training_meta.json (git-ignored)
├── requirements.txt
└── LICENSE
```

---

## Tech Stack

- Python 3.10+, PyTorch, torchvision
- NumPy, Pandas, scikit-learn
- Matplotlib, Seaborn, Plotly
- Streamlit

---

*AI Citation: Claude Sonnet 4.6 (Anthropic) was used in this project*
