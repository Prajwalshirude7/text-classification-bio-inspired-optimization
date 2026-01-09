from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier


def get_model(model_name, params):
    """
    Returns the machine learning model based on model_name
    and hyperparameters optimized by bio-inspired algorithms
    """

    if model_name == "RandomForest":
        return RandomForestClassifier(**params, random_state=42)

    elif model_name == "LogisticRegression":
        return LogisticRegression(**params, max_iter=300)

    elif model_name == "SVM":
        return SVC(**params)

    elif model_name == "XGBoost":
        return XGBClassifier(**params, eval_metric="mlogloss")

    elif model_name == "MultinomialNB":
        return MultinomialNB(**params)

    elif model_name == "DecisionTree":
        return DecisionTreeClassifier(**params, random_state=42)

    elif model_name == "GradientBoosting":
        return GradientBoostingClassifier(**params, random_state=42)

    elif model_name == "AdaBoost":
        return AdaBoostClassifier(**params, random_state=42)

    elif model_name == "KNeighbors":
        return KNeighborsClassifier(**params)

    else:
        raise ValueError(f"Unsupported model: {model_name}")
