import joblib
import numpy as np

model = joblib.load("models/logistic_model.pkl")
vectorizer = joblib.load("models/tfidf.pkl")

text = input("Enter news text: ")

X = vectorizer.transform([text])
prediction = model.predict(X)[0]
probability = model.predict_proba(X)[0]

feature_names = vectorizer.get_feature_names_out()
coefs = model.coef_[0]
feature_values = X.toarray()[0]

# Get top contributing words
contributions = feature_values * coefs
top_indices = np.argsort(abs(contributions))[-10:]

print("\nPrediction:", "FAKE" if prediction == 1 else "REAL")
print("Confidence:", round(max(probability), 3))

print("\nTop contributing keywords:")
for idx in reversed(top_indices):
    if feature_values[idx] > 0:
        print(feature_names[idx], "→", round(contributions[idx], 4))
