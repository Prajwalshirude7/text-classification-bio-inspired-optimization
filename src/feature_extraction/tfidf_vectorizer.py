from sklearn.feature_extraction.text import TfidfVectorizer

def get_tfidf_features(text):
    vectorizer = TfidfVectorizer(max_features=2000)
    X = vectorizer.fit_transform(text)
    return X, vectorizer
