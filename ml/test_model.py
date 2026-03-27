import joblib

model = joblib.load("models/logistic_model.pkl")
vectorizer = joblib.load("models/tfidf.pkl")

text = "Breaking: Government confirms alien invasion"

X = vectorizer.transform([text])

print("Prediction:", model.predict(X))
print("Probabilities:", model.predict_proba(X))