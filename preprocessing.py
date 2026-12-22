
import pandas as pd

df = pd.read_csv(
    "dataset/PhiUSIIL_Phishing_URL_Dataset.csv",
    usecols=["URL", "label"]
)

print("=" * 55)
print("DATA PREPROCESSING")
print("=" * 55)

print("Original records:", len(df))

df = df.dropna(subset=["URL", "label"])
df["URL"] = df["URL"].str.strip()
df = df[df["URL"] != ""]
df = df[df["label"].isin([0, 1])]

print("Duplicate URLs:", df["URL"].duplicated().sum())

conflicts = df.groupby("URL")["label"].nunique()
conflicting_urls = conflicts[conflicts > 1].index

print("Conflicting URLs:", len(conflicting_urls))

df = df[~df["URL"].isin(conflicting_urls)]
df = df.drop_duplicates(subset=["URL"])
df = df.reset_index(drop=True)

print("\nRecords after preprocessing:", len(df))

print("\nClass distribution:")
print(df["label"].value_counts())

df.to_csv("dataset/cleaned_dataset.csv", index=False)

print("\nCleaned dataset saved successfully.")
print("Data preprocessing completed.")
