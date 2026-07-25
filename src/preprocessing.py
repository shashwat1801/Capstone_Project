import pandas as pd
import joblib
from pathlib import Path
from pandas.api.types import is_numeric_dtype
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# File Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "roadsafetydata_final_ml_ready.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


# Load Dataset
def load_dataset():
    print("=" * 60)
    print("Loading Dataset...")
    print("=" * 60)
    df = pd.read_csv(DATA_PATH)
    print("Dataset Shape:", df.shape)
    return df


# Data Preprocessing
def preprocess_data(df):
    print("\nEncoding categorical columns...\n")

    # Drop target and original Time column
    X = df.drop(columns=["Accident_severity", "Time"])
    y = df["Accident_severity"]
    feature_encoders = {}

    # Encode every non-numeric column
    for col in X.columns:
        if not is_numeric_dtype(X[col]):
            print(f"Encoding -> {col}")
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            feature_encoders[col] = le

    # Encode target
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y)

    # Save encoders
    joblib.dump(feature_encoders, MODEL_DIR / "feature_encoders.pkl")
    joblib.dump(target_encoder, MODEL_DIR / "target_encoder.pkl")
    print("\nRemaining non-numeric columns:")
    print(X.select_dtypes(exclude=["number"]).columns.tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nTrain Shape :", X_train.shape)
    print("Test Shape  :", X_test.shape)
    return (
        X_train,
        X_test,
        y_train,
        y_test,
        feature_encoders,
        target_encoder,
    )


# Main (Loading Dataset and Preprocessing)
if __name__ == "__main__":
    df = load_dataset()
    preprocess_data(df)
