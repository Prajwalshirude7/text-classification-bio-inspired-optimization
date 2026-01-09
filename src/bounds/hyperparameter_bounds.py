from mealpy.utils.problem import FloatVar

def get_bounds(model_name):

    if model_name == "XGBoost":
        return [
            FloatVar(50, 200, name="n_estimators"),
            FloatVar(3, 10, name="max_depth"),
            FloatVar(0.01, 0.3, name="learning_rate")
        ]

    if model_name == "SVM":
        return [
            FloatVar(0.1, 50, name="C"),
            FloatVar(0.0001, 1, name="gamma")
        ]

    if model_name == "MultinomialNB":
        return [FloatVar(0.01, 5, name="alpha")]
