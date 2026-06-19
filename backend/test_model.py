import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load model
model = joblib.load("disease_model.pkl")
encoder = joblib.load("label_encoder.pkl")

# Load testing dataset
test_df = pd.read_csv("../data/Testing.csv")

# Remove unwanted column if present
test_df.drop("Unnamed: 133", axis=1, errors="ignore", inplace=True)

# Features and target
X_test = test_df.drop("prognosis", axis=1)
y_test = test_df["prognosis"]

# Encode target
y_test = encoder.transform(y_test)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))