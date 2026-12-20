"""
Unlox AIML Minor Project 7
Title: CNN Image Classification (MNIST) and Streamlit Application
Author: Varun D Sawalkar

This single Python file contains both required parts of the assignment:
  - Part A: Convolutional Neural Network (CNN) for MNIST Handwritten Digit Classification
  - Part B: Streamlit Application — Student Marks & SGPA Calculator

Usage:
  1. Run Part A (CNN training, evaluation, and plots):
       python Varun_D_Sawalkar_CNN_Streamlit_Project.py
     Optional flags:
       python Varun_D_Sawalkar_CNN_Streamlit_Project.py --epochs 6 --output-dir ./cnn_outputs

  2. Run Part B (Streamlit web application):
       streamlit run Varun_D_Sawalkar_CNN_Streamlit_Project.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np

# Use a non-interactive backend when running Part A from CLI or headless environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==============================================================================
# PART A: CNN IMAGE CLASSIFICATION (MNIST HANDWRITTEN DIGITS 0-9)
# ==============================================================================

MNIST_CLASS_NAMES = [f"Digit {i}" for i in range(10)]
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def set_reproducibility_seed(seed: int = 42) -> None:
    """Fix random seeds across NumPy and PyTorch for reproducible results."""
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_preprocess_mnist(
    data_dir: str = "./data",
    batch_size: int = 128,
    val_size: int = 10000,
    seed: int = 42,
):
    """
    Step 1 & 2: Load the MNIST dataset, inspect shapes/counts, and preprocess.

    Preprocessing pipeline:
      - ToTensor(): Converts 28x28 uint8 PIL images [0, 255] -> float32 tensors [0.0, 1.0]
        with shape (1, 28, 28).
      - Normalize(mean=0.1307, std=0.3081): Standardizes pixel intensities to zero mean
        and unit variance for faster, more stable gradient descent.
      - Labels are integer class indices in {0, 1, ..., 9}, compatible with CrossEntropyLoss.
    """
    import torch
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, transforms

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )

    full_train_ds = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_ds = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )

    train_size = len(full_train_ds) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(
        full_train_ds, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    sample_img, _ = full_train_ds[0]
    dataset_info = {
        "dataset_name": "MNIST Handwritten Digits",
        "image_shape": list(sample_img.shape),
        "num_classes": 10,
        "class_names": MNIST_CLASS_NAMES,
        "total_train_pool": len(full_train_ds),
        "train_samples": train_size,
        "val_samples": val_size,
        "test_samples": len(test_ds),
        "normalization_mean": MNIST_MEAN,
        "normalization_std": MNIST_STD,
    }
    return full_train_ds, test_ds, train_loader, val_loader, test_loader, dataset_info


def build_cnn_model():
    """
    Step 3: Create a compact, well-regularized Convolutional Neural Network.

    Architecture:
      - Block 1: Conv2d(1 -> 16, 3x3, pad=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2)
                 Output: 16 x 14 x 14
      - Block 2: Conv2d(16 -> 32, 3x3, pad=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2)
                 Output: 32 x 7 x 7
      - Classifier: Flatten(1568) -> Dropout(0.25) -> Linear(1568 -> 64) -> ReLU
                    -> Dropout(0.25) -> Linear(64 -> 10)
    """
    import torch.nn as nn

    class MNISTConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=0.25),
                nn.Linear(32 * 7 * 7, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.25),
                nn.Linear(64, 10),
            )

        def forward(self, x):
            x = self.features(x)
            return self.classifier(x)

    return MNISTConvNet()


def format_model_summary(model) -> Tuple[str, int, int]:
    """Build a readable layer-by-layer model summary string with output shapes and parameter counts."""
    import torch

    rows: List[Tuple[str, str, int]] = []
    hooks = []

    def make_hook(layer_name: str):
        def hook(_module, _inp, out):
            shape = list(out.shape)
            shape[0] = -1  # batch dimension placeholder
            params = sum(p.numel() for p in _module.parameters())
            rows.append((layer_name, str(shape), params))

        return hook

    for name, module in model.named_modules():
        if len(list(module.children())) == 0 and name:
            hooks.append(module.register_forward_hook(make_hook(f"{name} ({module.__class__.__name__})")))

    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 1, 28, 28)
        model(dummy)

    for h in hooks:
        h.remove()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    lines = [
        "=" * 74,
        f"{'Layer (type)':<38} {'Output Shape':<20} {'Param #':>12}",
        "=" * 74,
    ]
    for lname, shape_str, pcount in rows:
        lines.append(f"{lname:<38} {shape_str:<20} {pcount:>12,}")
    lines.extend(
        [
            "=" * 74,
            f"Total params:     {total_params:,}",
            f"Trainable params: {trainable_params:,}",
            f"Non-trainable:    {total_params - trainable_params:,}",
            "=" * 74,
        ]
    )
    return "\n".join(lines), total_params, trainable_params


def train_and_validate(
    model,
    train_loader,
    val_loader,
    epochs: int = 6,
    lr: float = 1e-3,
    device: str = "cpu",
) -> Dict[str, List[float]]:
    """Train the CNN and record training/validation loss and accuracy per epoch."""
    import torch
    import torch.nn as nn

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, epochs + 1):
        # --- Training phase ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # --- Validation phase ---
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_running_loss += loss.item() * images.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_running_loss / val_total
        val_acc = 100.0 * val_correct / val_total

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
        )

    return history


def evaluate_on_test(model, test_loader, device: str = "cpu") -> Dict[str, Any]:
    """Step 4 & 5: Evaluate on unseen test data and collect predictions & confusion matrix."""
    import torch
    import torch.nn as nn

    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    all_labels: List[int] = []
    all_preds: List[int] = []
    all_confs: List[float] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)

            total_loss += loss.item() * images.size(0)
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_confs.extend(confs.cpu().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    confs_arr = np.array(all_confs)

    test_loss = total_loss / len(y_true)
    test_acc = 100.0 * float((y_true == y_pred).mean())

    # Build 10x10 confusion matrix
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    # Per-class precision, recall, F1, accuracy
    per_class = []
    for cls in range(10):
        tp = int(cm[cls, cls])
        fp = int(cm[:, cls].sum() - tp)
        fn = int(cm[cls, :].sum() - tp)
        support = int(cm[cls, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class.append(
            {
                "digit": cls,
                "support": support,
                "correct": tp,
                "precision": round(precision * 100, 2),
                "recall": round(recall * 100, 2),
                "f1": round(f1 * 100, 2),
            }
        )

    correct_indices = np.where(y_true == y_pred)[0].tolist()
    incorrect_indices = np.where(y_true != y_pred)[0].tolist()

    return {
        "test_loss": round(test_loss, 4),
        "test_acc": round(test_acc, 2),
        "total_test": int(len(y_true)),
        "total_correct": int((y_true == y_pred).sum()),
        "total_incorrect": int((y_true != y_pred).sum()),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "y_true": all_labels,
        "y_pred": all_preds,
        "confs": [round(float(c), 4) for c in confs_arr],
        "correct_indices": correct_indices,
        "incorrect_indices": incorrect_indices,
    }


def save_part_a_visuals(
    full_train_ds,
    test_ds,
    summary_text: str,
    history: Dict[str, List[float]],
    eval_results: Dict[str, Any],
    output_dir: str,
) -> Dict[str, str]:
    """Generate clean, high-resolution figures for the PDF report."""
    os.makedirs(output_dir, exist_ok=True)
    paths: Dict[str, str] = {}

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    # 1. Sample MNIST images (one clear example per digit 0-9)
    fig, axes = plt.subplots(2, 5, figsize=(7.0, 3.2), dpi=220)
    found: Dict[int, np.ndarray] = {}
    for idx in range(len(full_train_ds)):
        img_tensor, label = full_train_ds[idx]
        if label not in found:
            raw_img = img_tensor.squeeze(0).numpy() * MNIST_STD + MNIST_MEAN
            found[label] = np.clip(raw_img, 0.0, 1.0)
        if len(found) == 10:
            break

    for digit, ax in enumerate(axes.flat):
        ax.imshow(found[digit], cmap="gray")
        ax.set_title(f"Class {digit}", fontsize=10, fontweight="bold", color="#1e3a5f")
        ax.axis("off")
    fig.suptitle(
        "MNIST Dataset Sample Images (28x28 Grayscale, Classes 0-9)",
        fontsize=11.5,
        fontweight="bold",
        color="#1e3a5f",
    )
    fig.subplots_adjust(top=0.84, bottom=0.04, left=0.03, right=0.97, hspace=0.38, wspace=0.14)
    p1 = os.path.join(output_dir, "fig1_mnist_samples.png")
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    paths["samples"] = p1

    # 2. Model Summary Terminal Screenshot Visual
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=220)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.axis("off")
    ax.text(
        0.02,
        0.96,
        "MNISTConvNet — PyTorch Model Summary\n\n" + summary_text,
        fontfamily="monospace",
        fontsize=8.2,
        color="#e2e8f0",
        va="top",
        ha="left",
        transform=ax.transAxes,
    )
    p2 = os.path.join(output_dir, "fig2_model_summary.png")
    fig.savefig(p2, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)
    paths["model_summary"] = p2

    # 3. Training vs Validation Accuracy & Loss Curves
    epochs = history["epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=220)

    ax1.plot(epochs, history["train_acc"], marker="o", linewidth=2, color="#1e3a5f", label="Train Accuracy")
    ax1.plot(epochs, history["val_acc"], marker="s", linewidth=2, color="#0d9488", label="Validation Accuracy")
    ax1.set_title("Training & Validation Accuracy", fontweight="bold", color="#1e3a5f")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(epochs)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True)

    ax2.plot(epochs, history["train_loss"], marker="o", linewidth=2, color="#1e3a5f", label="Train Loss")
    ax2.plot(epochs, history["val_loss"], marker="s", linewidth=2, color="#d97706", label="Validation Loss")
    ax2.set_title("Training & Validation Loss", fontweight="bold", color="#1e3a5f")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.set_xticks(epochs)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    p3 = os.path.join(output_dir, "fig3_training_curves.png")
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    paths["training_curves"] = p3

    # 4. Confusion Matrix on 10,000 Test Images
    cm = np.array(eval_results["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=220)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Image Count", fontsize=9.5)
    ax.set_title(
        f"Test Set Confusion Matrix (Accuracy: {eval_results['test_acc']:.2f}%, n={eval_results['total_test']:,})",
        fontweight="bold",
        color="#1e3a5f",
        pad=10,
    )
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("Actual Digit")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))

    thresh = cm.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if cm[i, j] > thresh else "#1f2937",
                fontweight="bold" if i == j else "normal",
            )
    plt.tight_layout()
    p4 = os.path.join(output_dir, "fig4_confusion_matrix.png")
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    paths["confusion_matrix"] = p4

    # 5. Correct vs Incorrect Sample Predictions
    correct_sample = eval_results["correct_indices"][:5]
    incorrect_sample = eval_results["incorrect_indices"][:5]
    y_true = eval_results["y_true"]
    y_pred = eval_results["y_pred"]
    confs = eval_results["confs"]

    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.8), dpi=220)
    for col, idx in enumerate(correct_sample):
        img_tensor, _ = test_ds[idx]
        raw = np.clip(img_tensor.squeeze(0).numpy() * MNIST_STD + MNIST_MEAN, 0.0, 1.0)
        ax = axes[0, col]
        ax.imshow(raw, cmap="gray")
        ax.set_title(
            f"True: {y_true[idx]} | Pred: {y_pred[idx]}\nConf: {confs[idx]*100:.1f}%",
            fontsize=8.5,
            color="#047857",
            fontweight="bold",
        )
        ax.axis("off")

    for col in range(5):
        ax = axes[1, col]
        if col < len(incorrect_sample):
            idx = incorrect_sample[col]
            img_tensor, _ = test_ds[idx]
            raw = np.clip(img_tensor.squeeze(0).numpy() * MNIST_STD + MNIST_MEAN, 0.0, 1.0)
            ax.imshow(raw, cmap="gray")
            ax.set_title(
                f"True: {y_true[idx]} | Pred: {y_pred[idx]}\nConf: {confs[idx]*100:.1f}%",
                fontsize=8.5,
                color="#b91c1c",
                fontweight="bold",
            )
        ax.axis("off")

    fig.suptitle(
        "Sample Test Predictions — Top: Correct Predictions | Bottom: Misclassified Digits",
        fontsize=10.8,
        fontweight="bold",
        color="#1e3a5f",
    )
    fig.subplots_adjust(top=0.82, bottom=0.04, left=0.03, right=0.97, hspace=0.52, wspace=0.15)
    p5 = os.path.join(output_dir, "fig5_predictions.png")
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    paths["predictions"] = p5

    return paths


def run_part_a_cnn(epochs: int = 6, batch_size: int = 128, output_dir: str = "./cnn_outputs") -> Dict[str, Any]:
    """Execute the complete Part A CNN workflow from data loading to evaluation and explanation."""
    import torch

    set_reproducibility_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n" + "=" * 74)
    print("PART A: CNN IMAGE CLASSIFICATION ON MNIST")
    print("=" * 74)

    full_train_ds, test_ds, train_loader, val_loader, test_loader, dataset_info = load_and_preprocess_mnist(
        batch_size=batch_size
    )
    print(f"Dataset:        {dataset_info['dataset_name']}")
    print(f"Image Shape:    {tuple(dataset_info['image_shape'])} (Channels, Height, Width)")
    print(f"Classes (10):   {', '.join(dataset_info['class_names'])}")
    print(
        f"Sample Counts:  Train={dataset_info['train_samples']:,} | "
        f"Validation={dataset_info['val_samples']:,} | Test={dataset_info['test_samples']:,}"
    )

    model = build_cnn_model()
    summary_text, total_params, trainable_params = format_model_summary(model)
    print("\nModel Architecture Summary:")
    print(summary_text)

    print(f"\nTraining MNISTConvNet on {device.upper()} for {epochs} epochs...")
    history = train_and_validate(model, train_loader, val_loader, epochs=epochs, device=device)

    print("\nEvaluating on 10,000 unseen test images...")
    eval_results = evaluate_on_test(model, test_loader, device=device)
    print(
        f"Test Loss: {eval_results['test_loss']:.4f} | "
        f"Test Accuracy: {eval_results['test_acc']:.2f}% "
        f"({eval_results['total_correct']:,}/{eval_results['total_test']:,} correct, "
        f"{eval_results['total_incorrect']} errors)"
    )

    # Show sample actual vs predicted labels
    print("\nSample Correct Predictions (Test Set):")
    for idx in eval_results["correct_indices"][:5]:
        print(
            f"  Test #{idx:<5d} -> Actual: {eval_results['y_true'][idx]} | "
            f"Predicted: {eval_results['y_pred'][idx]} | Confidence: {eval_results['confs'][idx]*100:.2f}%"
        )

    print("\nSample Incorrect Predictions (Test Set):")
    for idx in eval_results["incorrect_indices"][:5]:
        print(
            f"  Test #{idx:<5d} -> Actual: {eval_results['y_true'][idx]} | "
            f"Predicted: {eval_results['y_pred'][idx]} | Confidence: {eval_results['confs'][idx]*100:.2f}%"
        )

    print("\nPlain-Language Result Explanation:")
    print(
        f"  The CNN learned spatial stroke patterns (edges, loops, and curves) across 28x28 "
        f"handwritten digits and achieved {eval_results['test_acc']:.2f}% test accuracy. "
        f"The remaining {eval_results['total_incorrect']} errors mostly come from ambiguous "
        f"handwriting where digits like 4/9, 3/5, or 7/2 share overlapping strokes."
    )

    figure_paths = save_part_a_visuals(
        full_train_ds, test_ds, summary_text, history, eval_results, output_dir
    )

    # Save structured metrics JSON for reporting/verification
    summary_payload = {
        "dataset_info": dataset_info,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "history": history,
        "test_loss": eval_results["test_loss"],
        "test_acc": eval_results["test_acc"],
        "total_test": eval_results["total_test"],
        "total_correct": eval_results["total_correct"],
        "total_incorrect": eval_results["total_incorrect"],
        "per_class": eval_results["per_class"],
        "confusion_matrix": eval_results["confusion_matrix"],
        "sample_correct": [
            {
                "index": idx,
                "actual": eval_results["y_true"][idx],
                "predicted": eval_results["y_pred"][idx],
                "confidence_pct": round(eval_results["confs"][idx] * 100, 2),
            }
            for idx in eval_results["correct_indices"][:5]
        ],
        "sample_incorrect": [
            {
                "index": idx,
                "actual": eval_results["y_true"][idx],
                "predicted": eval_results["y_pred"][idx],
                "confidence_pct": round(eval_results["confs"][idx] * 100, 2),
            }
            for idx in eval_results["incorrect_indices"][:5]
        ],
        "figure_paths": figure_paths,
    }
    json_path = os.path.join(output_dir, "cnn_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"\nSaved plots and metrics to: {os.path.abspath(output_dir)}")
    return summary_payload


# ==============================================================================
# PART B: STREAMLIT APPLICATION — STUDENT MARKS & SGPA CALCULATOR
# ==============================================================================

def percentage_to_grade(pct: float) -> Tuple[str, int]:
    """Map a subject percentage (0-100) to a standard 10-point university letter grade and grade points."""
    if pct >= 90:
        return "O", 10
    if pct >= 80:
        return "A+", 9
    if pct >= 70:
        return "A", 8
    if pct >= 60:
        return "B+", 7
    if pct >= 55:
        return "B", 6
    if pct >= 50:
        return "C", 5
    if pct >= 40:
        return "P", 4
    return "F", 0


def validate_student_inputs(
    student_name: str,
    subjects: List[Dict[str, Any]],
) -> List[str]:
    """Validate all user inputs and return a list of clear, actionable error messages."""
    errors: List[str] = []

    if not student_name or not student_name.strip():
        errors.append("Please enter the student's name before calculating.")

    if not subjects:
        errors.append("At least one subject is required.")
        return errors

    seen_names = set()
    for idx, subj in enumerate(subjects, start=1):
        name = str(subj.get("name", "")).strip()
        marks = subj.get("marks", 0.0)
        max_marks = subj.get("max_marks", 100.0)
        credits = subj.get("credits", 0)

        if not name:
            errors.append(f"Row {idx}: Subject name cannot be empty.")
        else:
            norm = name.lower()
            if norm in seen_names:
                errors.append(f"Row {idx}: Duplicate subject name '{name}'. Use unique names.")
            seen_names.add(norm)

        if max_marks <= 0:
            errors.append(f"Row {idx} ({name or 'Unnamed'}): Maximum marks must be greater than 0.")
        if marks < 0:
            errors.append(f"Row {idx} ({name or 'Unnamed'}): Marks obtained cannot be negative.")
        if max_marks > 0 and marks > max_marks:
            errors.append(
                f"Row {idx} ({name or 'Unnamed'}): Marks obtained ({marks:.1f}) cannot exceed maximum marks ({max_marks:.1f})."
            )
        if credits <= 0:
            errors.append(f"Row {idx} ({name or 'Unnamed'}): Credits must be at least 1.")

    return errors


def calculate_academic_performance(subjects: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute subject grades, overall percentage, weighted SGPA, and study insights."""
    rows: List[Dict[str, Any]] = []
    total_obtained = 0.0
    total_max = 0.0
    total_credits = 0
    weighted_points = 0.0
    failed_subjects: List[str] = []

    for subj in subjects:
        name = subj["name"].strip()
        marks = float(subj["marks"])
        max_marks = float(subj["max_marks"])
        credits = int(subj["credits"])

        pct = (marks / max_marks) * 100.0
        grade, gp = percentage_to_grade(pct)
        status = "Pass" if gp > 0 else "Fail"
        if gp == 0:
            failed_subjects.append(name)

        total_obtained += marks
        total_max += max_marks
        total_credits += credits
        weighted_points += gp * credits

        rows.append(
            {
                "Subject": name,
                "Marks": round(marks, 1),
                "Max Marks": round(max_marks, 1),
                "Percentage (%)": round(pct, 2),
                "Credits": credits,
                "Grade": grade,
                "Grade Points": gp,
                "Status": status,
            }
        )

    overall_pct = (total_obtained / total_max) * 100.0 if total_max > 0 else 0.0
    sgpa = weighted_points / total_credits if total_credits > 0 else 0.0

    if failed_subjects:
        standing = "Needs Improvement (Backlog)"
    elif overall_pct >= 75.0:
        standing = "First Class with Distinction"
    elif overall_pct >= 60.0:
        standing = "First Class"
    elif overall_pct >= 50.0:
        standing = "Second Class"
    else:
        standing = "Pass"

    sorted_rows = sorted(rows, key=lambda r: r["Percentage (%)"], reverse=True)
    strongest = sorted_rows[0]
    weakest = sorted_rows[-1]

    if failed_subjects:
        advice = f"Prioritize exam revision for failed subject(s): {', '.join(failed_subjects)}."
    elif weakest["Percentage (%)"] < 65.0:
        advice = f"Focus extra practice on {weakest['Subject']} ({weakest['Percentage (%)']:.1f}%) to lift your SGPA above {min(sgpa + 0.5, 10.0):.2f}."
    else:
        advice = f"Strong, balanced performance across all subjects — maintain momentum in {strongest['Subject']} ({strongest['Percentage (%)']:.1f}%)."

    return {
        "rows": rows,
        "total_obtained": round(total_obtained, 1),
        "total_max": round(total_max, 1),
        "overall_pct": round(overall_pct, 2),
        "total_credits": total_credits,
        "sgpa": round(sgpa, 2),
        "standing": standing,
        "strongest": strongest,
        "weakest": weakest,
        "failed_subjects": failed_subjects,
        "advice": advice,
    }


def run_part_b_streamlit_app() -> None:
    """Launch the Part B Streamlit Student Marks & SGPA Calculator web app."""
    import pandas as pd
    import streamlit as st

    st.set_page_config(
        page_title="Student Marks & SGPA Calculator",
        page_icon="📊",
        layout="wide",
    )

    st.title("Student Marks & SGPA Performance Calculator")
    st.caption(
        "Unlox AIML Minor Project 7 (Part B) — Enter subject marks and credits below "
        "to calculate grades, overall percentage, weighted SGPA, and study recommendations."
    )

    with st.expander("How to Use This App", expanded=False):
        st.markdown(
            "1. Enter your **Name**, **Semester**, and choose the **Number of Subjects** in the sidebar.\n"
            "2. Fill in each subject's **Name**, **Marks Obtained**, **Maximum Marks**, and **Credits** "
            "(or click **Load Sample Semester** to test immediately).\n"
            "3. Click **Calculate Results** to view KPI metrics, grade breakdown, visual score chart, "
            "and a downloadable report."
        )

    # Sidebar controls
    st.sidebar.header("Student Profile")
    use_sample = st.sidebar.button("Load Sample Semester")
    student_name = st.sidebar.text_input(
        "Student Name",
        value="Varun D Sawalkar",
        key="student_name",
    )
    semester = st.sidebar.selectbox(
        "Semester",
        options=[f"Semester {i}" for i in range(1, 9)],
        index=4,
        key="semester",
    )
    num_subjects = st.sidebar.number_input(
        "Number of Subjects",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
        key="num_subjects",
    )

    default_sample = [
        ("Deep Learning & CNNs", 92.0, 100.0, 4),
        ("Machine Learning", 86.0, 100.0, 4),
        ("Data Structures & Algorithms", 78.0, 100.0, 4),
        ("Database Management Systems", 81.0, 100.0, 3),
        ("Software Engineering", 74.0, 100.0, 3),
    ]

    if use_sample:
        for i, (sname, smarks, smax, scred) in enumerate(default_sample):
            if i < int(num_subjects):
                st.session_state[f"subj_name_{i}"] = sname
                st.session_state[f"subj_marks_{i}"] = smarks
                st.session_state[f"subj_max_{i}"] = smax
                st.session_state[f"subj_cred_{i}"] = scred

    st.subheader("1. Enter Subject Marks & Credits")
    subjects_input: List[Dict[str, Any]] = []

    for i in range(int(num_subjects)):
        fallback = default_sample[i] if i < len(default_sample) else (f"Subject {i + 1}", 75.0, 100.0, 3)
        c1, c2, c3, c4 = st.columns([3, 1.5, 1.5, 1.2])
        with c1:
            s_name = st.text_input(
                f"Subject {i + 1} Name",
                value=st.session_state.get(f"subj_name_{i}", fallback[0]),
                key=f"subj_name_{i}",
            )
        with c2:
            s_marks = st.number_input(
                "Marks Obtained",
                min_value=-50.0,
                max_value=500.0,
                value=float(st.session_state.get(f"subj_marks_{i}", fallback[1])),
                step=1.0,
                key=f"subj_marks_{i}",
            )
        with c3:
            s_max = st.number_input(
                "Max Marks",
                min_value=0.0,
                max_value=500.0,
                value=float(st.session_state.get(f"subj_max_{i}", fallback[2])),
                step=5.0,
                key=f"subj_max_{i}",
            )
        with c4:
            s_cred = st.number_input(
                "Credits",
                min_value=0,
                max_value=10,
                value=int(st.session_state.get(f"subj_cred_{i}", fallback[3])),
                step=1,
                key=f"subj_cred_{i}",
            )
        subjects_input.append(
            {"name": s_name, "marks": s_marks, "max_marks": s_max, "credits": s_cred}
        )

    calculate_clicked = st.button("Calculate Results", type="primary")

    if calculate_clicked:
        errors = validate_student_inputs(student_name, subjects_input)
        if errors:
            st.error("Please fix the following input issue(s):")
            for err in errors:
                st.warning(err)
            return

        result = calculate_academic_performance(subjects_input)
        st.success(f"Academic summary generated for **{student_name.strip()}** ({semester}).")

        # KPI Metrics Row
        st.subheader("2. Performance Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Marks", f"{result['total_obtained']:.1f} / {result['total_max']:.1f}")
        m2.metric("Overall Percentage", f"{result['overall_pct']:.2f}%")
        m3.metric("Weighted SGPA", f"{result['sgpa']:.2f} / 10.0")
        m4.metric("Academic Standing", result["standing"])

        # Detailed Grade Breakdown Table
        st.subheader("3. Subject-Wise Grade Breakdown")
        df = pd.DataFrame(result["rows"])
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Subject-Wise Bar Chart
        st.subheader("4. Visual Performance Chart")
        fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=180)
        names = [r["Subject"] for r in result["rows"]]
        pcts = [r["Percentage (%)"] for r in result["rows"]]
        bar_colors = ["#0d9488" if p >= 75 else ("#1e3a5f" if p >= 50 else "#b91c1c") for p in pcts]
        bars = ax.barh(names[::-1], pcts[::-1], color=bar_colors[::-1], height=0.58)
        ax.set_xlim(0, 108)
        ax.set_xlabel("Score (%)")
        ax.set_title(f"{student_name.strip()} — Subject Percentage Breakdown", fontweight="bold", color="#1e3a5f")
        ax.axvline(40, color="#b91c1c", linestyle="--", linewidth=1, alpha=0.6, label="Pass Threshold (40%)")
        for bar, val in zip(bars, pcts[::-1]):
            ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
        ax.legend(loc="lower right")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Actionable Recommendation & Downloadable Summary
        st.info(
            f"**Strongest Subject:** {result['strongest']['Subject']} ({result['strongest']['Percentage (%)']:.1f}%)  |  "
            f"**Weakest Subject:** {result['weakest']['Subject']} ({result['weakest']['Percentage (%)']:.1f}%)\n\n"
            f"**Recommendation:** {result['advice']}"
        )

        report_lines = [
            f"Student Marks & SGPA Report — {student_name.strip()} ({semester})",
            "-" * 60,
            f"Total Marks: {result['total_obtained']:.1f} / {result['total_max']:.1f}",
            f"Overall Percentage: {result['overall_pct']:.2f}%",
            f"Weighted SGPA: {result['sgpa']:.2f} / 10.00",
            f"Standing: {result['standing']}",
            "-" * 60,
        ]
        for r in result["rows"]:
            report_lines.append(
                f"{r['Subject']}: {r['Marks']}/{r['Max Marks']} ({r['Percentage (%)']}%) | "
                f"Credits: {r['Credits']} | Grade: {r['Grade']} ({r['Status']})"
            )
        report_lines.append("-" * 60)
        report_lines.append(f"Recommendation: {result['advice']}")

        st.download_button(
            label="Download Summary (.txt)",
            data="\n".join(report_lines),
            file_name=f"{student_name.strip().replace(' ', '_')}_SGPA_Summary.txt",
            mime="text/plain",
        )


# ==============================================================================
# ENTRY POINT ROUTER (CLI -> PART A | STREAMLIT -> PART B)
# ==============================================================================

def is_running_in_streamlit() -> bool:
    """Detect whether this script is currently executing inside `streamlit run`."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if is_running_in_streamlit():
        run_part_b_streamlit_app()
    else:
        parser = argparse.ArgumentParser(
            description="Unlox AIML Minor Project 7 — Part A (MNIST CNN) & Part B (Streamlit App)"
        )
        parser.add_argument("--epochs", type=int, default=6, help="Number of CNN training epochs (default: 6)")
        parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size (default: 128)")
        parser.add_argument(
            "--output-dir",
            type=str,
            default="./cnn_outputs",
            help="Directory to save Part A plots and metrics JSON",
        )
        args = parser.parse_args()
        run_part_a_cnn(epochs=args.epochs, batch_size=args.batch_size, output_dir=args.output_dir)
