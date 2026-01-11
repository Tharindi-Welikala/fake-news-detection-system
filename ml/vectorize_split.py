#TF-IDF and train/test split
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/processed/news_cleaned.csv")

X_text = df["clean_text"]
y = df["label"]

tfidf = TfidfVectorizer(max_features=5000)
X_text = X_text.fillna("").astype(str)
X = tfidf.fit_transform(X_text)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

joblib.dump(tfidf, "models/tfidf.pkl")
joblib.dump(X_train, "models/X_train.pkl")
joblib.dump(X_test, "models/X_test.pkl")
joblib.dump(y_train, "models/y_train.pkl")
joblib.dump(y_test, "models/y_test.pkl")

print("TF-IDF vectorization and dataset splitting completed.")
