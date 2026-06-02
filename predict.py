"""
predict.py — Classify a cable image as GOOD or BAD using a trained model.

Must run train.py first to generate models/best_model.pth.

Usage:
  python predict.py --image cable.jpg
  python predict.py --image cable.jpg --models models
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Import the model builder and input size from train.py
# This ensures predict.py always uses the exact same architecture
from train import INPUT_SIZE, build_model


# ── Load model ────────────────────────────────────────────────────────────────

def load_model(models_dir="models"):
    """
    Load the trained model and its metadata from disk.

    Returns:
        model       — the PyTorch model in eval mode
        idx_to_class — maps output index back to label name (e.g. {0: 'bad', 1: 'good'})
        meta        — the full metadata dict (model name, accuracy, etc.)
    """
    meta_path  = os.path.join(models_dir, "model_meta.json")
    model_path = os.path.join(models_dir, "best_model.pth")

    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"No metadata found at '{meta_path}'.\n"
            f"Run train.py first to generate a trained model.")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No model weights found at '{model_path}'.\n"
            f"Run train.py first to generate a trained model.")

    # Load saved metadata
    with open(meta_path) as f:
        meta = json.load(f)

    # Rebuild the exact same architecture used during training
    num_classes = len(meta["class_to_idx"])
    model = build_model(meta["model_name"], num_classes=num_classes)

    # Load the saved weights into the model
    # map_location="cpu" means it works even if you trained on GPU but predict on CPU
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()  # switch to inference mode (disables dropout etc.)

    # Flip the class mapping: we need index → name, not name → index
    # e.g. {"bad": 0, "good": 1}  becomes  {0: "bad", 1: "good"}
    idx_to_class = {v: k for k, v in meta["class_to_idx"].items()}

    return model, idx_to_class, meta


# ── Predict ───────────────────────────────────────────────────────────────────

def predict(image_path, model, idx_to_class):
    """
    Run a single image through the model and return the result.

    Returns:
        label      — "GOOD" or "BAD"
        confidence — percentage confidence in that prediction (0-100)
        all_probs  — confidence for every class, e.g. {"GOOD": "94.2%", "BAD": "5.8%"}
    """
    # Same preprocessing as validation in train.py — must match exactly
    transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std= [0.229, 0.224, 0.225]),
    ])

    # Open image and convert to RGB (handles grayscale / RGBA images safely)
    image  = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)  # add a batch dimension: [1, 3, 224, 224]

    with torch.no_grad():  # no gradient tracking needed for inference
        logits = model(tensor)                    # raw model output
        probs  = F.softmax(logits, dim=1)[0]      # convert to probabilities (sum to 1)

    # Pick the class with the highest probability
    pred_idx   = probs.argmax().item()
    label      = idx_to_class[pred_idx].upper()   # "good" → "GOOD"
    confidence = probs[pred_idx].item() * 100

    # Build a readable breakdown of all class probabilities
    all_probs = {
        idx_to_class[i].upper(): f"{p.item():.1%}"
        for i, p in enumerate(probs)
    }

    return label, confidence, all_probs


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Classify a cable image as GOOD or BAD.")
    parser.add_argument("--image",  required=True,
                        help="Path to the cable image to classify")
    parser.add_argument("--models", default="models",
                        help="Folder containing model files (default: models)")
    args = parser.parse_args()

    # Check the image file exists
    if not os.path.isfile(args.image):
        print(f"Error: image not found: {args.image}")
        sys.exit(1)

    # Load model
    try:
        model, idx_to_class, meta = load_model(args.models)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Run prediction
    try:
        label, confidence, all_probs = predict(args.image, model, idx_to_class)
    except Exception as e:
        print(f"Error during prediction: {e}")
        sys.exit(1)

    # Print result
    print(f"\n{'='*40}")
    print(f"  Image      : {os.path.basename(args.image)}")
    print(f"  Result     : {label}")
    print(f"  Confidence : {confidence:.1f}%")
    print(f"  All scores : {all_probs}")
    print(f"  Model      : {meta['model_name']} "
          f"(val acc: {meta['val_accuracy']}%)")
    print(f"  Trained at : {meta['trained_at']}")
    print(f"{'='*40}\n")

    # Exit code 0 = GOOD, 1 = BAD — useful for automation / scripting
    sys.exit(0 if label == "GOOD" else 1)


if __name__ == "__main__":
    main()
