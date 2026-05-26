"""
Streamlit dashboard for cell type classification.

Run with:  streamlit run app/dashboard.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from predict import load_model, predict_image  # noqa: E402

MODELS_DIR = Path("models")

st.set_page_config(page_title="Cell Type Classifier", layout="wide")
st.title("Cell Type Classification")
st.caption("Upload a microscopy image to classify the cell type.")

# ── sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Model info")
    meta_path = MODELS_DIR / "training_meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        st.write(f"**Architecture:** {meta['arch']}")
        st.write(f"**Classes:** {', '.join(meta['class_names'])}")
        st.write(f"**Test accuracy:** {meta.get('test_acc', 'N/A'):.2%}")

        history = meta.get("history", [])
        if history:
            st.subheader("Training curves")
            df = pd.DataFrame(history)
            fig = px.line(df, x="epoch", y=["train_acc", "val_acc"],
                          labels={"value": "Accuracy", "variable": "Split"})
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No trained model found. Run `python src/train.py` first.")

# ── main ──────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader("Upload cell image (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded:
    col1, col2 = st.columns([1, 1])

    with col1:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Uploaded image", use_container_width=True)

    with col2:
        if not meta_path.exists():
            st.error("No trained model available.")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with st.spinner("Classifying..."):
                model, class_names = load_model(device)

                tmp_path = Path("/tmp/uploaded_cell_image.jpg")
                img.save(tmp_path)
                result = predict_image(tmp_path, model, class_names, device)

            st.success(f"Predicted: **{result['predicted_class']}**")
            st.metric("Confidence", f"{result['confidence']:.2%}")

            probs_df = pd.DataFrame(
                result["all_probs"].items(), columns=["Class", "Probability"]
            ).sort_values("Probability", ascending=True)
            fig = px.bar(probs_df, x="Probability", y="Class", orientation="h",
                         title="Class probabilities")
            st.plotly_chart(fig, use_container_width=True)
