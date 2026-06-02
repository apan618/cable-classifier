"""
train.py — Train a cable inspection classifier using transfer learning.

How it works:
  - Loads images from dataset/train/ and dataset/val/
  - Fine-tunes a pretrained model (EfficientNet, ResNet, or MobileNet)
  - Saves the best model weights to models/best_model.pth
  - Saves metadata (class names, accuracy) to models/model_meta.json

Usage:
  python train.py
  python train.py --model resnet18 --epochs 20 --batch 32
"""

import argparse
import json
import os
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm  # progress bar


# ── Constants ────────────────────────────────────────────────────────────────

# All three supported models expect 224x224 pixel images
INPUT_SIZE = 224

# The three supported model architectures
MODELS = {
    "efficientnet_b0": lambda: models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT),
    "resnet18":        lambda: models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT),
    "mobilenet_v2":    lambda: models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.DEFAULT),
}


# ── Model builder ─────────────────────────────────────────────────────────────

def build_model(model_name, num_classes=2):
    """
    Load a pretrained model and swap its final layer for our 2-class head.

    Transfer learning: the model already knows how to detect edges, shapes,
    textures from ImageNet. We only retrain the last layer for GOOD vs BAD.
    """
    model = MODELS[model_name]()

    if model_name == "resnet18":
        # ResNet's final layer is called 'fc'
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif model_name == "mobilenet_v2":
        # MobileNet's final layer is classifier[1]
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    elif model_name == "efficientnet_b0":
        # EfficientNet's final layer is also classifier[1]
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    return model


# ── Image transforms ──────────────────────────────────────────────────────────

def get_transforms():
    """
    Define how images are preprocessed before being fed to the model.

    Training: includes random flips/rotations to make the model more robust.
    Validation: no augmentation — we want clean, consistent evaluation.

    The Normalize values are the standard ImageNet mean and std — required
    because the pretrained weights were trained on those normalised values.
    """
    train_transforms = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.RandomHorizontalFlip(),          # randomly mirror images
        transforms.RandomRotation(10),              # rotate up to 10 degrees
        transforms.ColorJitter(brightness=0.2,
                               contrast=0.2),       # vary lighting slightly
        transforms.ToTensor(),                      # convert PIL image to tensor
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std= [0.229, 0.224, 0.225]),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std= [0.229, 0.224, 0.225]),
    ])

    return train_transforms, val_transforms


# ── Training and validation loops ─────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one full pass over the training data and update model weights."""
    model.train()  # enable dropout / batch norm in training mode
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, leave=False, desc="  training"):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()           # clear gradients from last step
        outputs = model(images)         # forward pass
        loss = criterion(outputs, labels)  # compute loss
        loss.backward()                 # backpropagate
        optimizer.step()                # update weights

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total   += images.size(0)

    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    """Evaluate the model on the validation set (no weight updates)."""
    model.eval()  # disable dropout / batch norm variation
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():  # don't track gradients during validation
        for images, labels in tqdm(loader, leave=False, desc="  validating"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total   += images.size(0)

    return total_loss / total, correct / total


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train a cable inspection classifier.")
    parser.add_argument("--data",   default="dataset",
                        help="Root folder containing train/ and val/ (default: dataset)")
    parser.add_argument("--model",  default="efficientnet_b0",
                        choices=MODELS.keys(),
                        help="Model architecture to use (default: efficientnet_b0)")
    parser.add_argument("--epochs", type=int,   default=10,
                        help="Number of training epochs (default: 10)")
    parser.add_argument("--batch",  type=int,   default=16,
                        help="Batch size — reduce if you run out of memory (default: 16)")
    parser.add_argument("--lr",     type=float, default=1e-3,
                        help="Learning rate (default: 0.001)")
    parser.add_argument("--out",    default="models",
                        help="Folder to save model files (default: models)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # Use GPU if available, otherwise fall back to CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*55}")
    print(f"  Cable Inspection Classifier — Training")
    print(f"{'='*55}")
    print(f"  Device : {device}")
    print(f"  Model  : {args.model}")
    print(f"  Epochs : {args.epochs}")
    print(f"  Batch  : {args.batch}")
    print(f"  LR     : {args.lr}")
    print(f"{'='*55}\n")

    # ── Load datasets ─────────────────────────────────────────────────────────
    # ImageFolder automatically assigns class labels from subfolder names.
    # Folders are sorted alphabetically, so: bad=0, good=1
    train_tf, val_tf = get_transforms()

    train_dataset = datasets.ImageFolder(
        os.path.join(args.data, "train"), transform=train_tf)
    val_dataset   = datasets.ImageFolder(
        os.path.join(args.data, "val"),   transform=val_tf)

    print(f"Classes found : {train_dataset.classes}")
    print(f"Class mapping : {train_dataset.class_to_idx}  (name → index)")
    print(f"Train images  : {len(train_dataset)}")
    print(f"Val images    : {len(val_dataset)}\n")

    if len(train_dataset) == 0:
        print("ERROR: No training images found. Check your dataset/ folder structure.")
        return
    if len(val_dataset) == 0:
        print("ERROR: No validation images found. Check your dataset/ folder structure.")
        return

    # num_workers=0 is safer on Windows; increase on Linux/Mac for speed
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader   = DataLoader(
        val_dataset, batch_size=args.batch, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"))

    # ── Build model ───────────────────────────────────────────────────────────
    model = build_model(args.model, num_classes=len(train_dataset.classes))
    model = model.to(device)

    # CrossEntropyLoss is standard for multi-class classification
    criterion = nn.CrossEntropyLoss()
    # Adam optimizer adapts the learning rate automatically
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    # Halve the learning rate every 5 epochs so training stabilises
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_acc = 0.0
    model_path   = os.path.join(args.out, "best_model.pth")

    print(f"{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>9}  {'Val Loss':>8}  {'Val Acc':>7}")
    print("-" * 55)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(
            model, val_loader, criterion, device)
        scheduler.step()

        is_best = val_acc > best_val_acc
        marker  = "  ← best" if is_best else ""
        elapsed = time.time() - t0

        print(f"{epoch:>6}/{args.epochs}  "
              f"{train_loss:>10.4f}  {train_acc:>8.1%}  "
              f"{val_loss:>8.4f}  {val_acc:>7.1%}  "
              f"[{elapsed:.0f}s]{marker}")

        # Save whenever validation accuracy improves
        if is_best:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_path)

    # ── Save metadata ─────────────────────────────────────────────────────────
    # predict.py reads this file to know which model to load and how to map
    # output indices back to "good" / "bad" labels
    meta = {
        "model_name":   args.model,
        "class_to_idx": train_dataset.class_to_idx,
        "input_size":   INPUT_SIZE,
        "val_accuracy": round(best_val_acc * 100, 2),
        "trained_at":   datetime.now().isoformat(timespec="seconds"),
    }
    meta_path = os.path.join(args.out, "model_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  Training complete!")
    print(f"  Best val accuracy : {best_val_acc:.1%}")
    print(f"  Model saved to    : {model_path}")
    print(f"  Metadata saved to : {meta_path}")
    print(f"{'='*55}")
    print(f"\nTo classify a new image:")
    print(f"  python predict.py --image path/to/cable.jpg\n")


if __name__ == "__main__":
    main()
