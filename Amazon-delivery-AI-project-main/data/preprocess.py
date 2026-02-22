# data/preprocess.py

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from utils.logger import get_logger

logger = get_logger()

TARGET_COL = "delivery_risk"



NUMERIC_COLS = [
    "Agent_Age",
    "Agent_Rating",
    "Distance_km",
    "Distance_Traffic",
    "Traffic_Num",
    "Rating_Traffic",
    "Distance_Rating",
    "Speed_Estimate",
    "Hour_sin",
    "Hour_cos",
    "Order_Day",
    "Is_Peak",
    "Is_Weekend",
]

CATEGORICAL_COLS = [
    "Weather",
    "Traffic",
    "Vehicle",
    "Area",
    "Category",
    "Zone_ID"
]

DROP_COLS = [
    "Order_ID",
    "Pickup_Time",
    "Delivery_Time",
    "Order_Time",
    "Order_Date",
    "Order_Hour"
]



numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)
 
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, NUMERIC_COLS),
        ("cat", categorical_transformer, CATEGORICAL_COLS),
    ]
)



def create_target(df):
    df = df.copy()

    df[TARGET_COL] = 2  # On-Time
    df.loc[df["Delivery_Time"] > 120, TARGET_COL] = 1  # Delayed
    df.loc[df["Delivery_Time"] > 150, TARGET_COL] = 0  # At Risk

    return df




def preprocess_data(df):
    logger.info("Starting preprocessing")

    df = create_target(df)

    logger.info(
        f"Target distribution:\n{df[TARGET_COL].value_counts(normalize=True)}"
    )



    df["Order_Time"] = pd.to_datetime(
        df["Order_Time"],
        errors="coerce",
        format="%H:%M:%S"
    )

    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"],
        errors="coerce"
    )

    df["Order_Time"] = df["Order_Time"].ffill()
    df["Order_Date"] = df["Order_Date"].ffill()

    df["Order_Hour"] = df["Order_Time"].dt.hour
    df["Order_Day"] = df["Order_Date"].dt.dayofweek

    # Cyclical Encoding
    df["Hour_sin"] = np.sin(2 * np.pi * df["Order_Hour"] / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df["Order_Hour"] / 24)

    df["Is_Peak"] = df["Order_Hour"].apply(
        lambda x: 1 if 11 <= x <= 14 or 18 <= x <= 21 else 0
    )

    df["Is_Weekend"] = df["Order_Day"].apply(
        lambda x: 1 if x >= 5 else 0
    )


    df["Distance_km"] = haversine_distance(
        df["Store_Latitude"],
        df["Store_Longitude"],
        df["Drop_Latitude"],
        df["Drop_Longitude"]
    )



    traffic_map = {
        "Low": 1,
        "Medium": 2,
        "High": 3,
        "Jam": 4,
    }

    df["Traffic_Num"] = df["Traffic"].map(traffic_map).fillna(1)

    df["Distance_Traffic"] = df["Distance_km"] * df["Traffic_Num"]
    df["Rating_Traffic"] = df["Agent_Rating"] * df["Traffic_Num"]

    # Interaction: Distance × Rating
    df["Distance_Rating"] = df["Distance_km"] / (df["Agent_Rating"] + 0.1)

    # Estimated Speed Feature
    df["Speed_Estimate"] = df["Distance_km"] / (df["Traffic_Num"] + 0.5)



    df["Zone_ID"] = (
        (df["Store_Latitude"].round(1).astype(str)) + "_" +
        (df["Store_Longitude"].round(1).astype(str))
    )



    df = df.drop(DROP_COLS, axis=1)



    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    y_train = y_train.astype(int)
    y_test = y_test.astype(int)


    logger.info("Preprocessing completed successfully")

    return X_train, X_test, y_train, y_test, preprocessor




def get_feature_names(preprocessor):
    num_features = NUMERIC_COLS

    cat_features = (
        preprocessor
        .named_transformers_["cat"]
        .named_steps["onehot"]
        .get_feature_names_out(CATEGORICAL_COLS)
    )

    return num_features + list(cat_features)




def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371

    lat1, lon1, lat2, lon2 = map(
        np.radians,
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2) ** 2 + \
        np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2

    c = 2 * np.arcsin(np.sqrt(a))

    return R * c
