from utils.logger import get_logger
from models.model_registry import get_models
from utils.class_weights import get_class_weights

logger = get_logger()

def train_all_models(X_train, y_train, X_test=None, y_test=None):
    models = get_models()
    trained_models = {}

    class_weights = get_class_weights(y_train)
    logger.info(f"Training {len(models)} classical models")

    for name, model in models.items():
        logger.info(f"Training model: {name}")

        # Apply class weights where supported
        if name in ["LogisticRegression", "DecisionTree", "RandomForest"]:
            model.set_params(class_weight=class_weights)

        # Train model
        model.fit(X_train, y_train)

        # Evaluate
        score = model.score(X_test, y_test)
        logger.info(f"{name} Accuracy: {score:.4f}")

        trained_models[name] = model

    logger.info("All classical models trained successfully")

    return trained_models