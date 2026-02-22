# utils/simple_eda.py

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import os


def generate_basic_plots(df):
    os.makedirs("eda_outputs", exist_ok=True)

    # ==============================
    # 1️⃣ Histogram (Delivery Time)
    # ==============================
    if "Delivery_Time" in df.columns:
        plt.figure(figsize=(6,4))
        sns.histplot(df["Delivery_Time"], bins=30)
        plt.title("Distribution of Delivery Time")
        plt.xlabel("Delivery Time (minutes)")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig("eda_outputs/histogram_delivery_time.png", dpi=300)
        plt.close()

   # ==============================
# 2️⃣ Bar Chart (Categorical Column)
# ==============================
# Pick a categorical column from your CSV
def generate_basic_plots(df):
    import os
    import matplotlib.pyplot as plt

    os.makedirs("eda_outputs", exist_ok=True)

    # Pick first categorical column
    categorical_candidates = ["Traffic", "Weather", "Vehicle", "Area", "Category"]
    bar_col = next((col for col in categorical_candidates if col in df.columns), None)

    if bar_col:
        plt.figure(figsize=(6,4))
        df[bar_col].value_counts().plot(kind="bar")
        plt.title(f"{bar_col} Distribution")
        plt.xlabel(bar_col)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig("eda_outputs/bar_categorical_distribution.png", dpi=300)
        plt.close()
    else:
        print("⚠️ No categorical column found for bar chart")
    # ==============================
    # 3️⃣ Box Plot (Traffic vs Delivery Time)
    # ==============================
    if "Traffic" in df.columns and "Delivery_Time" in df.columns:
        plt.figure(figsize=(6,4))
        sns.boxplot(x="Traffic", y="Delivery_Time", data=df)
        plt.title("Delivery Time by Traffic Condition")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig("eda_outputs/boxplot_traffic_delivery.png", dpi=300)
        plt.close()

    print("✅ Basic EDA plots generated successfully")