# Create your views here.
import joblib
import os
import numpy as np
from django.shortcuts import render

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, 'classifier/ml_models/logistic_model.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'classifier/ml_models/tfidf.pkl')

# load model and vectorizer once :-)
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

def predict_view(request):
    prediction = None
    confidence = None
    keywords = []

    if request.method == "POST":
        text = request.POST.get("news_text")

        X = vectorizer.transform([text])
        pred = model.predict(X)[0]
        prob = model.predict_proba(X).max()

        prediction = "Fake" if pred == 1 else "Real"
        confidence = round(prob * 100, 2)

        # get the top keywords contributing to the prediction
        feature_names = vectorizer.get_feature_names_out()
        coef = model.coef_[0]
        top_idx = np.argsort(coef)[-5:]
        keywords = [feature_names[i] for i in top_idx]

    return render(request, "classifier/index.html", {
        "prediction": prediction,
        "confidence": confidence,
        "keywords": keywords
    })
