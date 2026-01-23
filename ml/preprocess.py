import pandas as pd
import nltk
import re
from nltk.corpus import stopwords

#clean and preprocess the text data

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df = pd.read_csv("data/processed/news_dataset.csv")

df["clean_text"] = df["text"].apply(clean_text)

df.to_csv("data/processed/news_cleaned.csv", index=False)

print("Text preprocessing completed.")
