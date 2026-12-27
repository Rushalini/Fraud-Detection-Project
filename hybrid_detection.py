import pandas as pd
import joblib
import numpy as np

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Split dataset
from sklearn.model_selection import train_test_split

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30,
    random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    random_state=42, stratify=y_temp
)

# Load trained models
rf_model = joblib.load("models/random_forest.pkl")
iso_model = joblib.load("models/isolation_forest.pkl")

# Random Forest fraud probability
rf_score = rf_model.predict_proba(X_val)[:, 1]

# Isolation Forest anomaly score
iso_score = -iso_model.decision_function(X_val)

# Normalize anomaly score using training scores
iso_train_score = -iso_model.decision_function(X_train)

minimum = iso_train_score.min()
maximum = iso_train_score.max()

anomaly_score = (
    (iso_score - minimum) / (maximum - minimum)
)

anomaly_score = np.clip(anomaly_score, 0, 1)

# Combine both scores
hybrid_score = (0.7 * rf_score) + (0.3 * anomaly_score)

# Initial threshold
hybrid_prediction = (hybrid_score >= 0.4).astype(int)

# Display results
results = pd.DataFrame({
    "Actual": y_val.values,
    "Random_Forest_Score": rf_score,
    "Anomaly_Score": anomaly_score,
    "Hybrid_Score": hybrid_score,
    "Prediction": hybrid_prediction
})

print("\nHybrid Model Results:")
print(results.head(10))

print("\nHybrid Model Evaluation:")

from sklearn.metrics import classification_report

print(classification_report(
    y_val,
    hybrid_prediction,
    zero_division=0
))

print("\nHybrid model completed!")
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

print("\nHYBRID MODEL PERFORMANCE")

print("Confusion Matrix:")
print(confusion_matrix(y_val, hybrid_prediction))

print("Precision:",
      precision_score(y_val, hybrid_prediction, zero_division=0))

print("Recall:",
      recall_score(y_val, hybrid_prediction, zero_division=0))

print("F1 Score:",
      f1_score(y_val, hybrid_prediction, zero_division=0))

print("PR-AUC:",
      average_precision_score(y_val, hybrid_score))
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# Random Forest evaluation
rf_prediction = rf_model.predict(X_val)

# Isolation Forest evaluation
iso_prediction = (iso_model.predict(X_val) == -1).astype(int)

# Compare all three models
models_results = {
    "Random Forest": (rf_prediction, rf_score),
    "Isolation Forest": (iso_prediction, anomaly_score),
    "Hybrid Model": (hybrid_prediction, hybrid_score)
}

print("\nMODEL PERFORMANCE COMPARISON")

for name, (prediction, score) in models_results.items():

    print("\n", name)

    print("Precision:",
          precision_score(y_val, prediction, zero_division=0))

    print("Recall:",
          recall_score(y_val, prediction, zero_division=0))

    print("F1 Score:",
          f1_score(y_val, prediction, zero_division=0))

    print("PR-AUC:",
          average_precision_score(y_val, score))
    from sklearn.metrics import precision_score, recall_score, f1_score

print("\nHYBRID THRESHOLD TUNING")

for threshold in [0.2, 0.3, 0.4, 0.5, 0.6]:

    prediction = (hybrid_score >= threshold).astype(int)

    precision = precision_score(
        y_val, prediction, zero_division=0
    )

    recall = recall_score(
        y_val, prediction, zero_division=0
    )

    f1 = f1_score(
        y_val, prediction, zero_division=0
    )

    print("\nThreshold:", threshold)
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 Score:", round(f1, 3))
    # FINAL TEST DATA EVALUATION

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)

rf_test_score = rf_model.predict_proba(X_test)[:, 1]

iso_test_score = -iso_model.decision_function(X_test)

iso_test_anomaly = np.clip(
    (iso_test_score - minimum) / (maximum - minimum),
    0,
    1
)

hybrid_test_score = (
    0.7 * rf_test_score +
    0.3 * iso_test_anomaly
)

hybrid_test_prediction = (
    hybrid_test_score >= 0.4
).astype(int)

print("\nFINAL HYBRID MODEL TEST RESULTS")

print(classification_report(
    y_test,
    hybrid_test_prediction,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, hybrid_test_prediction))

print(
    "Test PR-AUC:",
    average_precision_score(y_test, hybrid_test_score)
)