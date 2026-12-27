
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 55)
print("   AI-BASED FINANCIAL FRAUD DETECTION")
print("   MODEL TRAINING STARTED")
print("=" * 55)

# 1. PROJECT PATHS

DATA_FILE = os.path.join("dataset", "creditcard.csv")
MODEL_FOLDER = "models"

os.makedirs(MODEL_FOLDER, exist_ok=True)

# 2. LOAD DATASET

print("\nLoading dataset...")

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}"
    )

df = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 3. DATA PREPROCESSING

print("\nPreprocessing data...")

if "Class" not in df.columns:
    raise ValueError("Class column not found in dataset!")

df = df.dropna()

X = df.drop(columns=["Class"])
y = df["Class"].astype(int)

feature_columns = X.columns.tolist()

print("Features:", len(feature_columns))
print("Genuine transactions:", (y == 0).sum())
print("Fraud transactions:", (y == 1).sum())

# 4. SPLIT DATASET

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. FEATURE SCALING

print("\nCreating StandardScaler...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(
    scaler,
    os.path.join(MODEL_FOLDER, "scaler.pkl")
)

joblib.dump(
    feature_columns,
    os.path.join(MODEL_FOLDER, "feature_columns.pkl")
)

print("scaler.pkl saved successfully!")

# 6. RANDOM FOREST MODEL

print("\nTraining Random Forest...")

random_forest = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

random_forest.fit(X_train_scaled, y_train)

joblib.dump(
    random_forest,
    os.path.join(MODEL_FOLDER, "random_forest.pkl")
)

print("Random Forest model saved!")

# 7. ISOLATION FOREST MODEL

print("\nTraining Isolation Forest...")

normal_transactions = X_train_scaled[
    (y_train.to_numpy() == 0)
]

isolation_forest = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

isolation_forest.fit(normal_transactions)

joblib.dump(
    isolation_forest,
    os.path.join(MODEL_FOLDER, "isolation_forest.pkl")
)

print("Isolation Forest model saved!")

# 8. RANDOM FOREST EVALUATION

print("\nRANDOM FOREST EVALUATION")

rf_predictions = random_forest.predict(X_test_scaled)

print(
    "Accuracy:",
    round(accuracy_score(y_test, rf_predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        rf_predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))

# 9. ISOLATION FOREST EVALUATION

print("\nISOLATION FOREST EVALUATION")

iso_predictions = isolation_forest.predict(X_test_scaled)

# -1 means anomaly, 1 means normal
iso_predictions = (iso_predictions == -1).astype(int)

print(
    "Accuracy:",
    round(accuracy_score(y_test, iso_predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        iso_predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, iso_predictions))

# 10. FINAL OUTPUT

print("\n" + "=" * 55)
print("       TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("\nFiles saved inside models folder:")

for filename in [
    "scaler.pkl",
    "feature_columns.pkl",
    "random_forest.pkl",
    "isolation_forest.pkl"
]:
    print("   ", filename)

print("\nYou can now integrate the trained models with app.py.")
