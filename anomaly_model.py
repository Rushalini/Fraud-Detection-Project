import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# Separate features and labels
X = data.drop("Class", axis=1)
y = data["Class"]

# Split training data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Create Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination=0.00173,
    random_state=42,
    n_jobs=-1
)

# Train model without fraud labels
print("Training Isolation Forest...")

model.fit(X_train)

print("Training completed!")

# Generate anomaly scores
scores = -model.decision_function(X_train)

print("Sample anomaly scores:")
print(scores[:10])

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/isolation_forest.pkl")

print("Isolation Forest saved successfully!")
