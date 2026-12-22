
import pandas as pd

# Load the original dataset
df = pd.read_csv(
    "dataset/PhiUSIIL_Phishing_URL_Dataset.csv"
)

print("=" * 55)
print("PHISHING URL DETECTION SYSTEM")
print("DATASET ANALYSIS")
print("=" * 55)

print("\nTotal records:", df.shape[0])
print("Total columns:", df.shape[1])

print("\nDataset column names:")
print(df.columns.tolist())

print("\nTotal missing values:")
print(df.isnull().sum().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nDataset analysis completed successfully.")
