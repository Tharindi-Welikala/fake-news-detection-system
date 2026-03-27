import joblib

vectorizer = joblib.load("models/tfidf.pkl")

text = ["This is a sample news article"]

X = vectorizer.transform(text)

print("Shape:", X.shape)
print("Features:", vectorizer.get_feature_names_out()[:10])