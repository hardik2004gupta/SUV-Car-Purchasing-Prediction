import streamlit as st

# MUST be the first Streamlit command
st.set_page_config(page_title="SUV Prediction", page_icon="🚗")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# -----------------------------------
# Load & Train Model (Cached)
# -----------------------------------
@st.cache_resource
def load_model():
    df = pd.read_csv("suv_data.csv")

    X = df.iloc[:, [2, 3]]  # Age & Salary
    y = df.iloc[:, 4]       # Purchased column

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=1
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)

    accuracy = model.score(X_test_scaled, y_test)

    return model, scaler, accuracy


model, scaler, accuracy = load_model()


# -----------------------------------
# UI
# -----------------------------------
st.image("suv_car.jpeg", width=350)

st.title("🚗 SUV Car Purchasing Prediction")

st.write(
    "This app predicts whether a customer will purchase an SUV "
    "based on their age and salary."
)

st.write(f"📊 Model Accuracy: **{accuracy:.2f}**")


# -----------------------------------
# User Input
# -----------------------------------
age = st.slider("Select Age", 18, 100, 30)
salary = st.slider("Select Salary", 10000, 200000, 50000, step=1000)


# -----------------------------------
# Prediction
# -----------------------------------
if st.button("Predict"):

    input_data = np.array([[age, salary]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.success("✅ This person is likely to purchase the SUV.")
    else:
        st.warning("❌ This person is unlikely to purchase the SUV.")

    st.write(f"🔮 Purchase Probability: **{probability:.2%}**")
