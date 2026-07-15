import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from preprocessing import load_dataset, preprocess_data

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"
REPORT_DIR = OUTPUT_DIR / "reports"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# Load Dataset
print("=" * 60)
print("MODEL EVALUATION")
print("=" * 60)
df = load_dataset()
X_train, X_test, y_train, y_test, feature_encoders, target_encoder = preprocess_data(df)

# Load Trained Model
model = joblib.load(MODEL_DIR / "random_forest.pkl")

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy : {accuracy:.4f}")

# Classification Report
target_names = target_encoder.classes_
report = classification_report(
    y_test, y_pred, target_names=target_names, output_dict=True
)
report_df = pd.DataFrame(report).transpose()
print("\nClassification Report\n")
print(report_df)

# Save CSV
report_df.to_csv(REPORT_DIR / "classification_report.csv", index=True)

# Save TXT
with open(REPORT_DIR / "classification_report.txt", "w") as f:
    f.write(classification_report(y_test, y_pred, target_names=target_names))


# Confusion Matrix
display_labels = ["Fatal Injury", "Serious Injury", "Slight Injury"]
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, index=display_labels, columns=display_labels)
cm_df.to_csv(REPORT_DIR / "confusion_matrix.csv")
plt.figure(figsize=(8, 6))
sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(PLOT_DIR / "confusion_matrix.png", dpi=300)
plt.show()

# Feature Importance
importance = pd.DataFrame(
    {"Feature": X_train.columns, "Importance": model.feature_importances_}
)
importance = importance.sort_values(by="Importance", ascending=False)

# Save complete feature importance
importance.to_csv(REPORT_DIR / "feature_importance.csv", index=False)
print("\nTop 10 Important Features\n")
print(importance.head(10))
top10 = importance.head(10)
plt.figure(figsize=(10, 6))
sns.barplot(data=top10, x="Importance", y="Feature")
plt.title("Top 10 Important Features")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(PLOT_DIR / "feature_importance.png", dpi=300)
plt.show()
print("\nEvaluation Completed Successfully!")
print("\nFiles Saved")
print("✓ outputs/plots/confusion_matrix.png")
print("✓ outputs/plots/feature_importance.png")
print("✓ outputs/reports/classification_report.txt")
print("✓ outputs/reports/classification_report.csv")
print("✓ outputs/reports/confusion_matrix.csv")
print("✓ outputs/reports/feature_importance.csv")
