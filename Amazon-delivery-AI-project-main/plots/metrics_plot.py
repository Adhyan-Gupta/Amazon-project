import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


# Ensure plots directory exists
os.makedirs("plots", exist_ok=True)


def plot_conf_matrix(y_true, y_pred, title):
    """
    Standard Confusion Matrix
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {title}")
    plt.tight_layout()
    plt.savefig(f"plots/conf_matrix_{title}.png", dpi=300)
    plt.close()


def plot_normalized_conf_matrix(y_true, y_pred, title):
    """
    Normalized Confusion Matrix (percentage)
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Greens")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Normalized Confusion Matrix - {title}")
    plt.tight_layout()
    plt.savefig(f"plots/norm_conf_matrix_{title}.png", dpi=300)
    plt.close()


def plot_classification_metrics(y_true, y_pred, title):
    """
    Precision, Recall, F1-score per class
    """
    report = classification_report(y_true, y_pred, output_dict=True)
    classes = list(report.keys())[:-3]  # remove avg rows

    precision = [report[c]["precision"] for c in classes]
    recall = [report[c]["recall"] for c in classes]
    f1 = [report[c]["f1-score"] for c in classes]

    x = np.arange(len(classes))

    plt.figure(figsize=(8, 5))
    plt.bar(x - 0.2, precision, width=0.2, label="Precision")
    plt.bar(x, recall, width=0.2, label="Recall")
    plt.bar(x + 0.2, f1, width=0.2, label="F1-score")

    plt.xticks(x, classes)
    plt.ylim(0, 1)
    plt.title(f"Per-Class Metrics - {title}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"plots/class_metrics_{title}.png", dpi=300)
    plt.close()


def plot_model_accuracy(results_dict):
    """
    Compare accuracy of multiple models
    results_dict = {model_name: accuracy}
    """
    names = list(results_dict.keys())
    accuracies = list(results_dict.values())

    plt.figure(figsize=(8, 5))
    plt.bar(names, accuracies)
    plt.xticks(rotation=45)
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison")
    plt.tight_layout()
    plt.savefig("plots/model_accuracy_comparison.png", dpi=300)
    plt.close()