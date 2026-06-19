import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("../data/Training.csv")

# Remove unwanted column
if "Unnamed: 133" in df.columns:
    df.drop("Unnamed: 133", axis=1, inplace=True)

# Features and target
X = df.drop("prognosis", axis=1)
y = df["prognosis"]

# Encode target
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))

# Save model
joblib.dump(model, "disease_model.pkl")
joblib.dump(encoder, "label_encoder.pkl")

print("Model saved successfully")