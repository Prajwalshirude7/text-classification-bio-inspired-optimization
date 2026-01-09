import pandas as pd
from sklearn.model_selection import train_test_split
from src.feature_extraction.tfidf_vectorizer import get_tfidf_features

def load_data():

    data = pd.read_csv("data/text_doc_classification.csv")

    X_text = data["Text"].astype(str)
    y = data["Label"]

    X, vectorizer = get_tfidf_features(X_text)

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
