
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Fraud Detection System",
    page_icon="🔐",
    layout="wide"
)

# ---------------- FILE PATHS ----------------

MODEL_FOLDER = "models"
DATASET_PATH = "dataset/creditcard.csv"

# ---------------- LOAD TRAINED MODELS ----------------

@st.cache_resource
def load_models():
    rf_model = joblib.load(
        os.path.join(MODEL_FOLDER, "random_forest.pkl")
    )

    iso_model = joblib.load(
        os.path.join(MODEL_FOLDER, "isolation_forest.pkl")
    )

    scaler = joblib.load(
        os.path.join(MODEL_FOLDER, "scaler.pkl")
    )

    feature_columns = joblib.load(
        os.path.join(MODEL_FOLDER, "feature_columns.pkl")
    )

    return rf_model, iso_model, scaler, feature_columns


try:
    rf_model, iso_model, scaler, feature_columns = load_models()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()


# ---------------- PREPARE INPUT DATA ----------------

def prepare_data(data):
    data = data.copy()

    # Arrange columns in the original training order
    data = data.reindex(columns=feature_columns, fill_value=0)

    # Apply the saved scaler only to the features it was trained on
    if hasattr(scaler, "feature_names_in_"):
        scale_columns = list(scaler.feature_names_in_)
        data[scale_columns] = scaler.transform(data[scale_columns])
    else:
        data = pd.DataFrame(
            scaler.transform(data),
            columns=feature_columns
        )

    return data


# ---------------- FRAUD PREDICTION ----------------

def predict_fraud(data):
    prepared_data = prepare_data(data)

    rf_prediction = rf_model.predict(prepared_data)
    iso_prediction = iso_model.predict(prepared_data)

    results = []

    for rf, iso in zip(rf_prediction, iso_prediction):
        if rf == 1 or iso == -1:
            results.append("Fraud")
        else:
            results.append("Genuine")

    return results, rf_prediction, iso_prediction


# ---------------- HEADER ----------------

st.title("🔐 AI-Based Financial Fraud Detection")
st.markdown(
    "### Hybrid Machine Learning and Anomaly Detection System"
)

st.write(
    "Detect suspicious financial transactions using "
    "Random Forest and Isolation Forest algorithms."
)

st.divider()


# ---------------- SIDEBAR ----------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Home",
        "Dashboard",
        "Single Transaction",
        "Batch Detection"
    ]
)


# ---------------- HOME PAGE ----------------

if page == "Home":

    st.subheader("Welcome to the Fraud Detection System")

    st.write(
        "This application uses a hybrid machine learning approach "
        "to identify potentially fraudulent transactions."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            "**Random Forest**\n\n"
            "Classifies transactions using patterns learned "
            "from the training dataset."
        )

    with col2:
        st.info(
            "**Isolation Forest**\n\n"
            "Identifies unusual transactions using anomaly detection."
        )

    st.success(
        "Both model outputs are combined to produce the final result."
    )

    st.subheader("Project Workflow")

    st.write(
        "Transaction Data → Preprocessing → Random Forest + "
        "Isolation Forest → Hybrid Prediction → Result"
    )


# ---------------- DASHBOARD PAGE ----------------

elif page == "Dashboard":

    st.subheader("📊 Transaction Dataset Dashboard")

    if os.path.exists(DATASET_PATH):

        df = pd.read_csv(DATASET_PATH)

        total = len(df)

        if "Class" in df.columns:

            fraud = int((df["Class"] == 1).sum())
            genuine = int((df["Class"] == 0).sum())

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Transactions", f"{total:,}")
            c2.metric("Fraud Transactions", f"{fraud:,}")
            c3.metric("Genuine Transactions", f"{genuine:,}")

            st.subheader("Transaction Distribution")

            chart_data = pd.DataFrame({
                "Transaction Type": ["Genuine", "Fraud"],
                "Count": [genuine, fraud]
            }).set_index("Transaction Type")

            st.bar_chart(chart_data)

            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)

        else:
            st.error("The dataset does not contain a Class column.")

    else:
        st.warning(
            "Dataset not found. Check that creditcard.csv "
            "is inside the dataset folder."
        )


# ---------------- SINGLE TRANSACTION PAGE ----------------

elif page == "Single Transaction":

    st.subheader("🔍 Check One Transaction")

    st.write(
        "Enter the transaction details below. "
        "The application will check whether it is suspicious."
    )

    amount = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=100.0,
        step=10.0
    )

    time_value = st.number_input(
        "Transaction Time",
        min_value=0.0,
        value=10000.0,
        step=100.0
    )

    st.markdown("### PCA Features")

    input_values = {}

    feature_names = list(feature_columns)

    cols = st.columns(3)

    for i, feature in enumerate(feature_names):

        with cols[i % 3]:

            if feature == "Amount":
                input_values[feature] = amount

            elif feature == "Time":
                input_values[feature] = time_value

            else:
                input_values[feature] = st.number_input(
                    feature,
                    value=0.0,
                    step=0.1,
                    key=f"single_{feature}"
                )

    if st.button("Detect Fraud", type="primary"):

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        try:
            results, rf_predictions, iso_predictions = predict_fraud(
                input_df
            )

            st.divider()

            if results[0] == "Fraud":

                st.error("🚨 FRAUDULENT / SUSPICIOUS TRANSACTION")

            else:

                st.success("✅ GENUINE TRANSACTION")

            col1, col2 = st.columns(2)

            col1.metric(
                "Random Forest",
                "Fraud" if rf_predictions[0] == 1 else "Genuine"
            )

            col2.metric(
                "Isolation Forest",
                "Anomaly" if iso_predictions[0] == -1 else "Normal"
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ---------------- BATCH DETECTION PAGE ----------------

elif page == "Batch Detection":

    st.subheader("📁 Upload Transaction Dataset")

    st.write(
        "Upload a CSV file containing transaction features "
        "to detect suspicious transactions."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")
            st.dataframe(uploaded_df.head(), use_container_width=True)

            if st.button("Analyze Transactions", type="primary"):

                input_df = uploaded_df.reindex(
                    columns=feature_columns,
                    fill_value=0
                )

                results, rf_predictions, iso_predictions = predict_fraud(
                    input_df
                )

                uploaded_df["Random Forest Prediction"] = [
                    "Fraud" if x == 1 else "Genuine"
                    for x in rf_predictions
                ]

                uploaded_df["Isolation Forest Prediction"] = [
                    "Anomaly" if x == -1 else "Normal"
                    for x in iso_predictions
                ]

                uploaded_df["Final Prediction"] = results

                fraud_count = results.count("Fraud")
                genuine_count = results.count("Genuine")

                c1, c2 = st.columns(2)

                c1.metric("Fraud Detected", fraud_count)
                c2.metric("Genuine Transactions", genuine_count)

                st.subheader("Detection Results")

                st.dataframe(
                    uploaded_df,
                    use_container_width=True
                )

                csv = uploaded_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Results",
                    data=csv,
                    file_name="fraud_detection_results.csv",
                    mime="text/csv"
                )

        except Exception as e:

            st.error(f"Batch detection error: {e}")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "AI-Based Financial Fraud Detection | "
    "Random Forest + Isolation Forest | Final Year Project"
)
