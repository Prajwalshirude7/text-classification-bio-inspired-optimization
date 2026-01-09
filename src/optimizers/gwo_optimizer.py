from mealpy import GWO
from src.objective.objective_function import objective_function

def optimize(model_name, bounds, X_train, y_train):
    """
    Grey Wolf Optimizer (GWO)
    """
    problem = {
        "bounds": bounds,
        "minmax": "min",
        "obj_func": lambda sol: objective_function(
            sol, model_name, X_train, y_train
        )
    }

    optimizer = GWO.OriginalGWO(
        epoch=20,
        pop_size=20
    )

    best_agent = optimizer.solve(problem)
    return best_agent.solution, -best_agent.target.fitness
