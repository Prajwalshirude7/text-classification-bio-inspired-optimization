"""
Runs all optimizer experiments for text classification
"""

import pandas as pd

from src.data_loader.load_data import load_data
from src.bounds.hyperparameter_bounds import get_bounds
from src.classifiers.model_factory import get_model
from src.utils.param_mapper import map_params
from src.evaluation.evaluate import evaluate

# Optimizers (NO DE)
from src.optimizers.pso_optimizer import optimize as pso
from src.optimizers.ga_optimizer import optimize as ga
from src.optimizers.gwo_optimizer import optimize as gwo
from src.optimizers.woa_optimizer import optimize as woa


def run_all_experiments():
    """
    Executes PSO, GA, GWO, and WOA for a given classifier
    and saves the comparison results.
    """

    # 🔹 Choose classifier here
    model_name = "XGBoost"

    # 🔹 Load data
    X_train, X_test, y_train, y_test = load_data()

    # 🔹 Get hyperparameter bounds
    bounds = get_bounds(model_name)

    # 🔹 Optimizers dictionary
    optimizers = {
        "PSO": pso,
        "GA": ga,
        "GWO": gwo,
        "WOA": woa
    }

    results = []

    # 🔹 Run experiments
    for optimizer_name, optimizer_func in optimizers.items():
        print(f"\nRunning {optimizer_name} optimization...")

        solution, cv_accuracy = optimizer_func(
            model_name, bounds, X_train, y_train
        )

        # 🔹 Train final model
        best_params = map_params(model_name, solution)
        model = get_model(model_name, best_params)
        model.fit(X_train, y_train)

        # 🔹 Evaluate
        test_accuracy, report = evaluate(model, X_test, y_test)

        results.append([
            model_name,
            optimizer_name,
            round(cv_accuracy, 4),
            round(test_accuracy, 4)
        ])

    # 🔹 Save results
    df = pd.DataFrame(
        results,
        columns=[
            "Classifier",
            "Optimizer",
            "CV Accuracy",
            "Test Accuracy"
        ]
    )

    df.to_csv("results/accuracy_results.csv", index=False)
    print("\n✅ Results saved to results/accuracy_results.csv")
    print(df)


# Optional: allows running this file directly
if __name__ == "__main__":
    run_all_experiments()
