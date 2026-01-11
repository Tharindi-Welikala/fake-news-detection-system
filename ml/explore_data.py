import pandas as pd
# to understand the dataset structure
true_df = pd.read_csv("data/raw/True.csv")
fake_df = pd.read_csv("data/raw/Fake.csv")

print("True Dataset")
print(true_df.head())
print(true_df.shape)

print("Fake Dataset")
print(fake_df.head())
print(fake_df.shape)