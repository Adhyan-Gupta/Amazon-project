from utils.logger import get_logger
from data.load_data import load_data
from data.preprocess import preprocess_data
from models.train import train_all_models
from models.evaluate import evaluate_all_models

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

logger = get_logger()


def main():
    logger.info("Pipeline started")

    # 1️⃣ Load & preprocess
    df = load_data()
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    # 2️⃣ Train classical models
    models = train_all_models(X_train, y_train, X_test, y_test)

    logger.info(f"Available models: {list(models.keys())}")

    # 3️⃣ Evaluate models
    results = evaluate_all_models(models, X_test, y_test)

    # 4️⃣ Model Performance Heatmap
    logger.info("Generating model performance heatmap")

    results_df = pd.DataFrame(results).T

    plt.figure(figsize=(8, 6))
    sns.heatmap(results_df, annot=True, cmap="Blues", fmt=".4f")
    plt.title("Model Performance Heatmap")
    plt.tight_layout()
    plt.savefig("model_performance_heatmap.png", dpi=300)
    plt.close()

    logger.info("Heatmap saved")



    logger.info("Pipeline completed successfully")
    return results 
if __name__ == "__main__":
    main()