from sklearn.utils.class_weight import compute_class_weight
import numpy as np

def get_class_weights(y, boost_factor=1.5):
    classes = np.unique(y)

    base_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y
    )

    weight_dict = dict(zip(classes, base_weights))

    # Boost At Risk (class 0)
    weight_dict[0] *= boost_factor
    weight_dict[1] *= 1.2

    return weight_dict
