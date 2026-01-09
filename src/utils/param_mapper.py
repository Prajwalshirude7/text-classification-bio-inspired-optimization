def map_params(model_name, solution):

    if model_name == "XGBoost":
        return {
            "n_estimators": int(solution[0]),
            "max_depth": int(solution[1]),
            "learning_rate": solution[2]
        }

    if model_name == "SVM":
        return {
            "C": solution[0],
            "gamma": solution[1]
        }

    if model_name == "MultinomialNB":
        return {
            "alpha": solution[0]
        }
