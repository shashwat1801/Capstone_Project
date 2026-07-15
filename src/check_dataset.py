import pandas as pd
from config import PROCESSED_DATA, TARGET_COLUMN

df = pd.read_csv(PROCESSED_DATA)

print("=" * 40)
print("DATASET CHECK")
print("=" * 40)

print(f"Shape: {df.shape}")

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nTarget Distribution:")
print(df[TARGET_COLUMN].value_counts())

print("\nData Types:")
print(df.dtypes)

print("\nFirst Five Rows:")
print(df.head())
