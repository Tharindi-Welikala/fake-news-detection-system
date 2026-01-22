import joblib
from sklearn.metrics import accuracy_score, classification_report

models = {
    "Logistic Regression": joblib.load("models/logistic_model.pkl"),
    "Naive Bayes": joblib.load("models/nb_model.pkl"),
    "Random Forest": joblib.load("models/rf_model.pkl")
}

X_test = joblib.load("models/X_test.pkl")
y_test = joblib.load("models/y_test.pkl")

for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")
    print(f"{name} Classification Report:")
    print(classification_report(y_test, y_pred))