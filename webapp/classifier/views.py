# Create your views here.
import joblib
import os
import numpy as np
from django.shortcuts import render
import time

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
        start = time.time()

        X = vectorizer.transform([text])

        # make prediction and calculate confidence
        pred = model.predict(X)[0]
        probs = model.predict_proba(X)[0]
        print("Probabilities:", probs)

        if pred == 0:
            prediction = "Fake"
            confidence = round(probs[list(model.classes_).index(0)] * 100, 2)
        else:
            prediction = "Real"
            confidence = round(probs[list(model.classes_).index(1)] * 100, 2)


        # get the top keywords contributing to the prediction
        feature_names = vectorizer.get_feature_names_out()
        coef = model.coef_[0]

        X_array = X.toarray()[0]
        if prediction == "Fake":
            important_indices = np.argsort(X_array * -coef)[-5:]
        else:
            important_indices = np.argsort(X_array * coef)[-5:]


        keywords = [
            feature_names[i] 
            for i in important_indices
            if X_array[i] > 0
        ]

        response_time = round(time.time() - start, 2)
        word_count = len(text.split())

    return render(request, "classifier/index.html", {
        "prediction": prediction,
        "confidence": confidence,
        "keywords": keywords,
        "response_time": response_time if request.method == "POST" else 0,
        "word_count": word_count if request.method == "POST" else 0
    })

#test
print("Model loaded:", model)
print("Vectorizer loaded:", vectorizer)
print("Classes:", model.classes_)