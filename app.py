# ---------------------------------------------------------
# Import required libraries
# ---------------------------------------------------------

import streamlit as st
import numpy as np
import pandas as pd
import joblib
from pyswarm import pso


# ---------------------------------------------------------
# Load saved models and preprocessing objects
# ---------------------------------------------------------

model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")


# ---------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Mobile Data Usage Optimizer",
    page_icon="📱",
    layout="centered"
)

st.title("📱 Mobile Data Usage Prediction & Optimization")


# ---------------------------------------------------------
# Sidebar Inputs
# ---------------------------------------------------------

st.sidebar.header("User Device Configuration")

device_model = st.sidebar.selectbox(
    "Device Model",
    label_encoders["device_model"].classes_
)

os = st.sidebar.selectbox(
    "Operating System",
    label_encoders["os"].classes_
)

app_usage_time = st.sidebar.slider(
    "App Usage Time (minutes/day)",
    0, 600, 200
)

screen_time = st.sidebar.slider(
    "Screen Time (hours/day)",
    0.0, 15.0, 5.0
)

battery_drain = st.sidebar.slider(
    "Battery Drain (mAh/day)",
    100, 4000, 1200
)

num_apps_installed = st.sidebar.slider(
    "Number of Apps Installed",
    1, 200, 50
)

age = st.sidebar.slider(
    "Age",
    10, 80, 30
)

gender = st.sidebar.selectbox(
    "Gender",
    label_encoders["gender"].classes_
)

user_behaviour = st.sidebar.selectbox(
    "User Behaviour",
    label_encoders["user_behaviour"].classes_
)


# ---------------------------------------------------------
# Encode categorical inputs
# ---------------------------------------------------------

device_model_encoded = label_encoders["device_model"].transform([device_model])[0]
os_encoded = label_encoders["os"].transform([os])[0]
gender_encoded = label_encoders["gender"].transform([gender])[0]
behaviour_encoded = label_encoders["user_behaviour"].transform([user_behaviour])[0]


# ---------------------------------------------------------
# Create feature array
# ---------------------------------------------------------

features = np.array([
    device_model_encoded,
    os_encoded,
    app_usage_time,
    screen_time,
    battery_drain,
    num_apps_installed,
    age,
    gender_encoded,
    behaviour_encoded
]).reshape(1, -1)


# ---------------------------------------------------------
# Scale features
# ---------------------------------------------------------

features_scaled = scaler.transform(features)


# ---------------------------------------------------------
# Predict button
# ---------------------------------------------------------

if st.button("Predict Data Usage"):

    prediction = model.predict(features_scaled)[0]

    st.success(f"📊 Predicted Data Usage: **{prediction:.2f} MB/day**")


# ---------------------------------------------------------
# PSO Optimization Section
# ---------------------------------------------------------

st.subheader("🔍 Find Optimal Configuration to Minimize Data Usage")


if st.button("Run Optimization"):

    # Objective function for PSO
    def objective_function(x):

        x = np.array(x).reshape(1, -1)

        prediction = model.predict(x)[0]

        return prediction


    # Define bounds
    lb = scaler.transform(np.array([[
        0, 0, 0, 0, 100, 1, 10, 0, 0
    ]]))[0]

    ub = scaler.transform(np.array([[
        len(label_encoders["device_model"].classes_) - 1,
        len(label_encoders["os"].classes_) - 1,
        600,
        15,
        4000,
        200,
        80,
        len(label_encoders["gender"].classes_) - 1,
        len(label_encoders["user_behaviour"].classes_) - 1
    ]]))[0]


    # Run PSO
    best_x, best_y = pso(
        objective_function,
        lb,
        ub,
        swarmsize=30,
        maxiter=50
    )


    # Convert back to original values
    best_x_actual = scaler.inverse_transform([best_x])[0]


    # Feature names
    feature_names = [
        "Device Model",
        "Operating System",
        "App Usage Time (minutes/day)",
        "Screen Time (hours/day)",
        "Battery Drain (mAh/day)",
        "Number of Apps Installed",
        "Age",
        "Gender",
        "User Behaviour Class"
    ]


    st.success("Optimal Feature Configuration Found")


    # Display results
    results_df = pd.DataFrame({
        "Feature": feature_names,
        "Optimal Value": np.round(best_x_actual, 4)
    })

    st.table(results_df)


    st.metric("Minimum Predicted Data Usage", f"{best_y:.2f} MB/day")
