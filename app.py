import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import requests

from datetime import datetime

from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor
)

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import (
    StandardScaler,
    LabelEncoder
)

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="KNN ML App",
    layout="wide"
)

# --------------------------------------------------
# Dark Classic UI
# --------------------------------------------------
st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3, h4 {
    color: #FAFAFA;
}

section[data-testid="stSidebar"] {
    background-color: #161B22;
}

.stButton>button {
    background-color: #262730;
    color: white;
    border-radius: 10px;
    border: 1px solid #444;
    padding: 0.5rem 1rem;
    font-weight: bold;
}

.stButton>button:hover {
    background-color: #3A3F4B;
    color: white;
}

div[data-baseweb="select"] > div {
    background-color: #262730;
    color: white;
}

.stDataFrame {
    border-radius: 10px;
}

.css-1d391kg {
    background-color: #161B22;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Logger
# --------------------------------------------------
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"[{timestamp}] {message}")

# --------------------------------------------------
# Session State
# --------------------------------------------------
if "df" not in st.session_state:
    st.session_state.df = None

if "df_clean" not in st.session_state:
    st.session_state.df_clean = None

# --------------------------------------------------
# Folder Setup
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "cleaned")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

log("Application Started")

# --------------------------------------------------
# Title
# --------------------------------------------------
st.title("🧠 KNN Model")
st.caption("Classification & Regression using K-Nearest Neighbors")

# --------------------------------------------------
# Sidebar : Hyperparameters
# --------------------------------------------------
st.sidebar.header("⚙️ KNN Hyperparameters")

task_type = st.sidebar.selectbox(
    "Task Type",
    ["Classification", "Regression"]
)

neighbors = st.sidebar.slider(
    "Number of Neighbors (K)",
    1,
    20,
    5
)

weights = st.sidebar.selectbox(
    "Weights",
    ["uniform", "distance"]
)

algorithm = st.sidebar.selectbox(
    "Algorithm",
    ["auto", "ball_tree", "kd_tree", "brute"]
)

metric = st.sidebar.selectbox(
    "Distance Metric",
    ["minkowski", "euclidean", "manhattan"]
)

use_grid = st.sidebar.checkbox("Use GridSearchCV")

log(f"Task={task_type}")

# --------------------------------------------------
# Step 1 : Data Ingestion
# --------------------------------------------------
st.header("Step 1 : Data Ingestion")

option = st.radio(
    "Choose Data Source",
    ["Download Dataset", "Upload CSV"]
)

df = st.session_state.df
raw_path = None

if option == "Download Dataset":

    if st.button("Download Iris Dataset"):

        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"

        response = requests.get(url)

        raw_path = os.path.join(RAW_DIR, "iris.csv")

        with open(raw_path, "wb") as f:
            f.write(response.content)

        df = pd.read_csv(raw_path)

        st.session_state.df = df

        st.success("Dataset downloaded successfully")

        log("Iris dataset downloaded")

if option == "Upload CSV":

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file:

        raw_path = os.path.join(
            RAW_DIR,
            uploaded_file.name
        )

        with open(raw_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        df = pd.read_csv(raw_path)

        st.session_state.df = df

        st.success("Dataset uploaded successfully")

        log("CSV uploaded")

# --------------------------------------------------
# Step 2 : EDA
# --------------------------------------------------
if df is not None:

    st.header("Step 2 : Exploratory Data Analysis")

    st.dataframe(df.head())

    col1, col2 = st.columns(2)

    with col1:
        st.info(f"Rows : {df.shape[0]}")
        st.info(f"Columns : {df.shape[1]}")

    with col2:
        st.warning("Missing Values")
        st.write(df.isnull().sum())

    numeric_df = df.select_dtypes(include=np.number)

    if not numeric_df.empty:

        st.subheader("Correlation Heatmap")

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            cmap="coolwarm",
            ax=ax
        )

        st.pyplot(fig)

    log("EDA completed")

# --------------------------------------------------
# Step 3 : Data Cleaning
# --------------------------------------------------
if df is not None:

    st.header("Step 3 : Data Cleaning")

    strategy = st.selectbox(
        "Missing Value Strategy",
        ["Mean", "Median", "Drop Rows"]
    )

    df_clean = df.copy()

    if strategy == "Drop Rows":

        df_clean.dropna(inplace=True)

    else:

        for col in df_clean.select_dtypes(include=np.number):

            if strategy == "Mean":

                df_clean[col] = df_clean[col].fillna(
                    df_clean[col].mean()
                )

            else:

                df_clean[col] = df_clean[col].fillna(
                    df_clean[col].median()
                )

    st.session_state.df_clean = df_clean

    st.success("Data cleaned successfully")

    log("Data cleaning completed")

# --------------------------------------------------
# Step 4 : Save Cleaned Data
# --------------------------------------------------
if st.button("Save Cleaned Dataset"):

    if st.session_state.df_clean is None:

        st.error("No cleaned data found")

    else:

        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        filename = f"cleaned_{ts}.csv"

        path = os.path.join(CLEAN_DIR, filename)

        st.session_state.df_clean.to_csv(
            path,
            index=False
        )

        st.success("Cleaned dataset saved")

        log(f"Saved cleaned data: {path}")

# --------------------------------------------------
# Step 5 : Load Cleaned Dataset
# --------------------------------------------------
st.header("Step 5 : Load Cleaned Dataset")

files = os.listdir(CLEAN_DIR)

df_model = None

if files:

    selected = st.selectbox(
        "Select Dataset",
        files
    )

    df_model = pd.read_csv(
        os.path.join(CLEAN_DIR, selected)
    )

    st.dataframe(df_model.head())

    log("Cleaned dataset loaded")

# --------------------------------------------------
# Step 6 : Train KNN
# --------------------------------------------------
if df_model is not None:

    st.header("Step 6 : Train KNN Model")

    target = st.selectbox(
        "Select Target Column",
        df_model.columns
    )

    X = df_model.drop(columns=[target])

    # Numeric only
    X = X.select_dtypes(include=np.number)

    y = df_model[target]

    # Encode target for classification
    if task_type == "Classification":

        if y.dtype == "object":

            encoder = LabelEncoder()

            y = encoder.fit_transform(y)

            log("Target encoded")

    # Scaling
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.25,
        random_state=42
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------
    if task_type == "Classification":

        model = KNeighborsClassifier(
            n_neighbors=neighbors,
            weights=weights,
            algorithm=algorithm,
            metric=metric
        )

        param_grid = {
            "n_neighbors": [3, 5, 7, 9],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"]
        }

    else:

        model = KNeighborsRegressor(
            n_neighbors=neighbors,
            weights=weights,
            algorithm=algorithm,
            metric=metric
        )

        param_grid = {
            "n_neighbors": [3, 5, 7, 9],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"]
        }

    # --------------------------------------------------
    # Train Button
    # --------------------------------------------------
    if st.button("🚀 Train Model"):

        # GridSearchCV
        if use_grid:

            st.info("Running GridSearchCV...")

            grid = GridSearchCV(
                model,
                param_grid,
                cv=5,
                scoring=(
                    "accuracy"
                    if task_type == "Classification"
                    else "neg_mean_squared_error"
                ),
                n_jobs=-1
            )

            grid.fit(X_train, y_train)

            model = grid.best_estimator_

            st.success("GridSearchCV Completed")

            st.subheader("Best Parameters")

            st.json(grid.best_params_)

            log(f"Best Params: {grid.best_params_}")

        else:

            model.fit(X_train, y_train)

            log("Model trained")

        # --------------------------------------------------
        # Predictions
        # --------------------------------------------------
        y_pred = model.predict(X_test)

        st.markdown("---")
        st.subheader("📊 Model Evaluation")

        # --------------------------------------------------
        # Classification
        # --------------------------------------------------
        if task_type == "Classification":

            acc = accuracy_score(y_test, y_pred)

            st.success(f"Accuracy : {acc:.4f}")

            # Confusion Matrix
            st.subheader("Confusion Matrix")

            cm = confusion_matrix(y_test, y_pred)

            fig, ax = plt.subplots(figsize=(6, 4))

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                ax=ax
            )

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

            st.pyplot(fig)

            # Classification Report
            st.subheader("Classification Report")

            report = classification_report(
                y_test,
                y_pred,
                output_dict=True
            )

            st.dataframe(
                pd.DataFrame(report).transpose()
            )

            log("KNN Classification completed")

        # --------------------------------------------------
        # Regression
        # --------------------------------------------------
        else:

            mse = mean_squared_error(
                y_test,
                y_pred
            )

            rmse = np.sqrt(mse)

            r2 = r2_score(
                y_test,
                y_pred
            )

            st.success(f"MSE : {mse:.4f}")
            st.success(f"RMSE : {rmse:.4f}")
            st.success(f"R² Score : {r2:.4f}")

            # Actual vs Predicted
            st.subheader("Actual vs Predicted")

            results = pd.DataFrame({
                "Actual": y_test,
                "Predicted": y_pred
            })

            st.dataframe(results.head(10))

            fig, ax = plt.subplots(figsize=(6, 4))

            ax.scatter(y_test, y_pred)

            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")

            ax.set_title(
                "Actual vs Predicted"
            )

            st.pyplot(fig)

            log("KNN Regression completed")

        # --------------------------------------------------
        # Save Model
        # --------------------------------------------------
        st.markdown("---")
        st.subheader("💾 Save Trained Model")

        model_name = (
            f"knn_{task_type.lower()}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
        )

        model_path = os.path.join(
            MODEL_DIR,
            model_name
        )

        # Save model + scaler
        model_data = {
            "model": model,
            "scaler": scaler,
            "features": X.columns.tolist()
        }

        with open(model_path, "wb") as f:
            pickle.dump(model_data, f)

        st.success(
            f"Model saved successfully in models/{model_name}"
        )

        log(f"Model saved: {model_path}")