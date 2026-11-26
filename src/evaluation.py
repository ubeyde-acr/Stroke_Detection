"""
Dataset loading, minority-class CT augmentation, and bootstrapped confidence interval evaluation
utilities for Brain CT Stroke Detection.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


def data_generator(
    path: str,
    target_size: tuple = (256, 256),
    augmentation: bool = False,
    augmentation_factor: int = 1,
) -> torch.Tensor:
    """
    Loads Brain CT slice images (.png, .jpg, .jpeg) from a directory, normalizes them to [0, 1]
    at 3x256x256 resolution, and optionally applies stochastic minority-class data augmentation.
    """
    image_list = []

    base_transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x[:3, :, :]),
    ])

    augmentation_transforms = [
        transforms.RandomHorizontalFlip(p=0.7),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.RandomResizedCrop(target_size, scale=(0.85, 1.0)),
    ]

    valid_exts = (".png", ".jpg", ".jpeg")
    for filename in sorted(os.listdir(path)):
        if filename.lower().endswith(valid_exts):
            img_path = os.path.join(path, filename)
            try:
                img = Image.open(img_path)
                img_tensor = base_transform(img)
                image_list.append(img_tensor)

                if augmentation:
                    for _ in range(augmentation_factor):
                        chosen_augs = np.random.choice(
                            augmentation_transforms,
                            size=np.random.randint(1, 4),
                            replace=False,
                        )
                        aug_pipeline = transforms.Compose([
                            transforms.Resize(target_size),
                            *chosen_augs,
                            transforms.ToTensor(),
                            transforms.Lambda(
                                lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x[:3, :, :]
                            ),
                        ])
                        image_list.append(aug_pipeline(img))
            except Exception as exc:
                print(f"Warning: Failed to load {img_path}: {exc}")

    return torch.stack(image_list)


class BinaryConfidenceAnalysis:
    """
    Computes binary classification metrics with bootstrapped 95% confidence intervals,
    normalized confusion matrices, and predicted probability distributions.
    """

    def __init__(self, model: torch.nn.Module, test_loader: torch.utils.data.DataLoader):
        self.model = model
        self.test_loader = test_loader
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def get_predictions(self):
        y_true, y_probs = [], []
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                probs = torch.sigmoid(outputs).cpu().numpy()
                y_true.extend(labels.cpu().numpy())
                y_probs.extend(probs)
        return np.array(y_true).squeeze(), np.array(y_probs).squeeze()

    def calculate_confidence_intervals(self, n_bootstraps: int = 1000, confidence_level: float = 0.95):
        y_true, y_probs = self.get_predictions()
        y_pred = (y_probs >= 0.5).astype(int)

        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_probs),
            "pr_auc": average_precision_score(y_true, y_probs),
        }

        bootstrap_metrics = {k: [] for k in metrics}
        n_samples = len(y_true)

        for _ in range(n_bootstraps):
            idx = np.random.choice(n_samples, n_samples, replace=True)
            if len(np.unique(y_true[idx])) < 2:
                continue
            b_true, b_probs, b_pred = y_true[idx], y_probs[idx], y_pred[idx]
            bootstrap_metrics["accuracy"].append(accuracy_score(b_true, b_pred))
            bootstrap_metrics["precision"].append(precision_score(b_true, b_pred, zero_division=0))
            bootstrap_metrics["recall"].append(recall_score(b_true, b_pred, zero_division=0))
            bootstrap_metrics["f1"].append(f1_score(b_true, b_pred, zero_division=0))
            bootstrap_metrics["roc_auc"].append(roc_auc_score(b_true, b_probs))
            bootstrap_metrics["pr_auc"].append(average_precision_score(b_true, b_probs))

        alpha = (1.0 - confidence_level) / 2.0
        ci_results = {}
        for k, val in metrics.items():
            lower, upper = np.percentile(bootstrap_metrics[k], [alpha * 100, (1.0 - alpha) * 100])
            ci_results[k] = {"value": val, "ci_lower": lower, "ci_upper": upper}

        return ci_results

    def plot_metrics_with_ci(self, figsize: tuple = (10, 6)):
        ci_results = self.calculate_confidence_intervals()
        names = list(ci_results.keys())
        values = [ci_results[m]["value"] for m in names]
        lower_err = [values[i] - ci_results[m]["ci_lower"] for i, m in enumerate(names)]
        upper_err = [ci_results[m]["ci_upper"] - values[i] for i, m in enumerate(names)]

        fig, ax = plt.subplots(figsize=figsize)
        bars = ax.bar(names, values, yerr=[lower_err, upper_err], capsize=5, alpha=0.8)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.3f}", ha="center", va="bottom")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score")
        ax.set_title("Model Performance Metrics with 95% Bootstrapped Confidence Intervals")
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        plt.tight_layout()
        return fig

    def plot_confusion_matrix(self, figsize: tuple = (8, 6)):
        y_true, y_probs = self.get_predictions()
        y_pred = (y_probs >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2%",
            cmap="Blues",
            xticklabels=["Normal (0)", "Stroke (1)"],
            yticklabels=["Normal (0)", "Stroke (1)"],
            ax=ax,
        )
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j + 0.5, i + 0.7, f"({cm[i, j]})", ha="center", va="center", color="black", fontweight="bold")
        ax.set_title("Normalized Confusion Matrix")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        plt.tight_layout()
        return fig

    def plot_probability_distribution(self, figsize: tuple = (10, 6)):
        y_true, y_probs = self.get_predictions()
        fig, ax = plt.subplots(figsize=figsize)
        sns.histplot(y_probs[y_true == 0], color="steelblue", alpha=0.5, bins=20, label="Normal (Class 0)", ax=ax)
        sns.histplot(y_probs[y_true == 1], color="crimson", alpha=0.5, bins=20, label="Stroke (Class 1)", ax=ax)
        ax.axvline(x=0.5, color="black", linestyle="--", label="Decision Threshold (0.5)")
        ax.set_title("Predicted Stroke Probability Distribution by True Class")
        ax.set_xlabel("Predicted Stroke Probability")
        ax.set_ylabel("Slice Count")
        ax.legend()
        ax.grid(linestyle="--", alpha=0.7)
        plt.tight_layout()
        return fig
