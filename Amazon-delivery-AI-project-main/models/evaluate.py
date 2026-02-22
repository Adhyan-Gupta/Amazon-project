import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)
CLASS_NAMES = ["At Risk", "Delayed", "On-Time"]
from utils.logger import get_logger
logger=get_logger()
from plots.metrics_plot import (
    plot_conf_matrix,
    plot_normalized_conf_matrix,
    plot_classification_metrics,
    plot_model_accuracy
)
def evaluate_all_models(models, X_test, y_test):
    results = {}
    accuracies = {}

    y_test_np = np.array(y_test)

    # Safe dense conversion
    if hasattr(X_test, "toarray"):
        X_eval = X_test.toarray()
    else:
        X_eval = X_test

    for name, model in models.items():
        logger.info(f"Evaluating model: {name}")

        # ===============================
        # 🔹 PREDICTIONS
        # ===============================
        y_pred = model.predict(X_eval)

        # ===============================
        # 🔹 METRICS
        # ===============================
        acc = accuracy_score(y_test_np, y_pred)
        f1 = f1_score(
            y_test_np,
            y_pred,
            average="weighted"
        )

        logger.info(
            f"{name} | Accuracy: {acc:.4f} | F1: {f1:.4f}"
        )

        logger.info(
            "\n" + classification_report(
                y_test_np,
                y_pred,
                target_names=CLASS_NAMES
            )
        )

        results[name] = {
            "accuracy": acc,
            "f1": f1
        }

        accuracies[name] = acc

        # ===============================
        # 🔹 PLOTS
        # ===============================
        plot_conf_matrix(
            y_test_np,
            y_pred,
            title=name
        )

        plot_normalized_conf_matrix(
            y_test_np,
            y_pred,
            title=name
        )

        plot_classification_metrics(
            y_test_np,
            y_pred,
            title=name
        )
        print("Unique classes:", np.unique(y_test_np))

    # ===============================
    # 🔹 MODEL COMPARISON
    # ===============================
    plot_model_accuracy(accuracies)

    return results