"""
Run inference on a single image or a folder of images.

Usage:
    python src/predict.py --image path/to/image.jpg
    python src/predict.py --image path/to/folder/
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from model import build_model
from preprocessing import val_transforms

MODELS_DIR = Path("models")


def load_model(device):
    meta_path = MODELS_DIR / "training_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError("No trained model found. Run train.py first.")
    with open(meta_path) as f:
        meta = json.load(f)
    model = build_model(meta["arch"], num_classes=len(meta["class_names"])).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "best_model.pt", map_location=device))
    model.eval()
    return model, meta["class_names"]


@torch.no_grad()
def predict_image(image_path: str, model, class_names, device) -> dict:
    img = Image.open(image_path).convert("RGB")
    tensor = val_transforms(img).unsqueeze(0).to(device)
    logits = model(tensor)
    probs = F.softmax(logits, dim=1).squeeze().cpu().tolist()
    pred_idx = int(torch.argmax(logits, dim=1).item())
    return {
        "file": str(image_path),
        "predicted_class": class_names[pred_idx],
        "confidence": round(probs[pred_idx], 4),
        "all_probs": {cls: round(p, 4) for cls, p in zip(class_names, probs)},
    }


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_model(device)

    path = Path(args.image)
    image_paths = list(path.glob("*.jpg")) + list(path.glob("*.png")) if path.is_dir() else [path]

    for img_path in image_paths:
        result = predict_image(img_path, model, class_names, device)
        print(f"{result['file']} -> {result['predicted_class']} ({result['confidence']:.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to image or folder")
    main(parser.parse_args())
