from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


def get_models():
    models = {

        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            solver="saga",
            random_state=42
        ),

        "DecisionTree": DecisionTreeClassifier(
            max_depth=10,
            random_state=42
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=800,
            max_depth=None,
            min_samples_split=3,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        ),

        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=42
        ),
    }

    return models