import pandas as pd
#label and combine the datasets
true_df = pd.read_csv("data/raw/True.csv")
fake_df = pd.read_csv("data/raw/Fake.csv")

true_df["label"] = 1   # Real news
fake_df["label"] = 0   # Fake news

df = pd.concat([true_df, fake_df], axis=0)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv("data/processed/news_dataset.csv", index=False)

print("Dataset prepared and saved to data/processed/news_dataset.csv")
