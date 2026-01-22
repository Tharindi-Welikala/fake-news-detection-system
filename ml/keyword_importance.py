import joblib
import numpy as np

# Load model and vectorizer
model = joblib.load("models/logistic_model.pkl")
vectorizer = joblib.load("models/tfidf.pkl")

feature_names = vectorizer.get_feature_names_out()
coefficients = model.coef_[0]

# Top fake news indicators
top_fake = np.argsort(coefficients)[-20:]
# Top real news indicators
top_real = np.argsort(coefficients)[:20]

print("\nTop Fake News Keywords:")
for idx in reversed(top_fake):
    print(feature_names[idx], ":", round(coefficients[idx], 4))

print("\nTop Real News Keywords:")
for idx in top_real:
    print(feature_names[idx], ":", round(coefficients[idx], 4))
