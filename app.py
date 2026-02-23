import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer

st.title("Disease Prediction System")

disease = st.sidebar.selectbox(
    "Select Disease",
    ("Diabetes", "Cancer")
)

# ---------------- DIABETES ----------------
if disease == "Diabetes":

    data = pd.read_csv("diabetes.csv")
    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    st.header("Diabetes Prediction")

    preg = st.number_input("Pregnancies")
    glucose = st.number_input("Glucose Level")
    bp = st.number_input("Blood Pressure")
    skin = st.number_input("Skin Thickness")
    insulin = st.number_input("Insulin Level")
    bmi = st.number_input("BMI")
    dpf = st.number_input("Diabetes Pedigree Function")
    age = st.number_input("Age")

    if st.button("Predict Diabetes"):
        input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.error("Diabetic")
        else:
            st.success("Not Diabetic")

# ---------------- CANCER ----------------
if disease == "Cancer":

    cancer = load_breast_cancer()
    X = cancer.data
    y = cancer.target

    model = LogisticRegression(max_iter=10000)
    model.fit(X, y)

    st.header("Breast Cancer Prediction")

    features = []
    for i in range(30):
        val = st.number_input(f"Feature {i+1}")
        features.append(val)

    if st.button("Predict Cancer"):
        input_data = np.array([features])
        prediction = model.predict(input_data)

        if prediction[0] == 0:
            st.error("Malignant Cancer Detected")
        else:
            st.success("Benign (No Cancer)")
