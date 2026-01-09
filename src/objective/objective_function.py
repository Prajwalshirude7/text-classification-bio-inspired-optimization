import numpy as np
from sklearn.model_selection import cross_val_score
from src.classifiers.model_factory import get_model
from src.utils.param_mapper import map_params

def objective_function(solution, model_name, X_train, y_train):
    try:
        params = map_params(model_name, solution)
        model = get_model(model_name, params)

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=2,
            scoring="accuracy"
        )

        return -np.mean(scores)

    except:
        return 1.0
