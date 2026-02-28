"""Train a ball classifier using MobileNetV3-Small with transfer learning.

Reads crops from data/crops/{ball_number}/ and trains a classifier.
Saves the model to models/ball_classifier.pth and class mapping to
models/classes.json.

Usage:
    python train.py [--epochs 30] [--batch-size 32] [--lr 0.001]
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


def build_model(num_classes):
    """Build MobileNetV3-Small with custom classifier head."""
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

    # Freeze early layers (features 0-8 out of 0-12).
    for i, layer in enumerate(model.features):
        if i < 9:
            for param in layer.parameters():
                param.requires_grad = False

    # Replace classifier head.
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.Hardswish(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes),
    )

    return model


def get_transforms():
    """Get train and validation transforms."""
    train_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.RandomRotation(360),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, val_transform


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train ball classifier")
    parser.add_argument("--data-dir", default="data/crops",
                        help="Directory with crop folders")
    parser.add_argument("--epochs", type=int, default=30, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--patience", type=int, default=7,
                        help="Early stopping patience (epochs)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset to get class names, then create split datasets.
    train_transform, val_transform = get_transforms()

    full_dataset = datasets.ImageFolder(args.data_dir, transform=train_transform)
    class_names = full_dataset.classes
    num_classes = len(class_names)

    print(f"Found {len(full_dataset)} images in {num_classes} classes: {class_names}")

    if num_classes < 2:
        print("Error: Need at least 2 classes to train. Record more ball videos.")
        return

    # 80/20 train/val split (stratified by class).
    indices = list(range(len(full_dataset)))
    targets = np.array(full_dataset.targets)
    train_indices, val_indices = [], []

    for cls in range(num_classes):
        cls_indices = np.where(targets == cls)[0]
        np.random.shuffle(cls_indices)
        split = int(0.8 * len(cls_indices))
        train_indices.extend(cls_indices[:split])
        val_indices.extend(cls_indices[split:])

    # Create subsets - validation uses val_transform.
    train_dataset = Subset(full_dataset, train_indices)

    val_full = datasets.ImageFolder(args.data_dir, transform=val_transform)
    val_dataset = Subset(val_full, val_indices)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=0, pin_memory=True)

    # Build model.
    model = build_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    # Training loop with early stopping.
    os.makedirs("models", exist_ok=True)
    best_val_acc = 0.0
    patience_counter = 0

    print(f"\n{'Epoch':>5} {'Train Loss':>11} {'Train Acc':>10} {'Val Loss':>9} {'Val Acc':>8}")
    print("-" * 48)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion,
                                                optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        print(f"{epoch:5d} {train_loss:11.4f} {train_acc:10.1%} {val_loss:9.4f} {val_acc:8.1%}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), "models/ball_classifier.pth")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
                break

    # Save class mapping.
    class_mapping = {str(i): name for i, name in enumerate(class_names)}
    with open("models/classes.json", "w") as f:
        json.dump(class_mapping, f, indent=2)

    print(f"\nBest validation accuracy: {best_val_acc:.1%}")
    print(f"Model saved to models/ball_classifier.pth")
    print(f"Classes saved to models/classes.json")


if __name__ == "__main__":
    main()
