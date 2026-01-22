import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

X_train = joblib.load("models/X_train.pkl")
X_test = joblib.load("models/X_test.pkl")
y_train = joblib.load("models/y_train.pkl")
y_test = joblib.load("models/y_test.pkl")

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Naive Bayes Results")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(model, "models/nb_model.pkl")
print("Naive Bayes model trained and saved to models/nb_model.pkl")