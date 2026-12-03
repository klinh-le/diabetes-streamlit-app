"""Diabetes Risk Predictor: BDA700 Milestone 2.

Loads the trained scikit-learn pipeline (imputer + scaler + logistic regression)
saved in classification_model.joblib and serves live predictions.
Run locally:  streamlit run classification_app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")

MODEL_PATH = Path(__file__).parent / "classification_model.joblib"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]


@st.cache_resource
def load_model():
    """Load the saved pipeline once and reuse it on every rerun."""
    return joblib.load(MODEL_PATH)


model = load_model()

# ---------------------------------------------------------------- Header ----
st.title("Diabetes Risk Predictor")
st.write(
    "Enter a patient's health measurements below and press **Predict** to see whether "
    "the model classifies the patient as likely to have diabetes."
)
st.caption(
    "Model: logistic regression trained on the Pima Indians Diabetes dataset "
    "(768 female patients, age 21 and over)."
)

with st.expander("How to use this app"):
    st.markdown(
        "1. Move each slider to the patient's value.\n"
        "2. Press **Predict**.\n"
        "3. Read the predicted class and the probability.\n\n"
        "The sliders start at typical (median) values from the training data."
    )

# ---------------------------------------------------------------- Inputs ----
with st.form("patient_form"):
    st.subheader("Patient measurements")
    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.slider("Pregnancies", 0, 17, 3, help="Number of times pregnant.")
        glucose = st.slider("Glucose (mg/dL)", 40, 200, 117,
                            help="Plasma glucose concentration, 2 hours into an oral glucose tolerance test.")
        blood_pressure = st.slider("Blood pressure (mm Hg)", 20, 125, 72,
                                   help="Diastolic blood pressure.")
        skin_thickness = st.slider("Skin thickness (mm)", 5, 100, 29,
                                   help="Triceps skinfold thickness.")

    with col2:
        insulin = st.slider("Insulin (mu U/mL)", 10, 850, 125,
                            help="2-hour serum insulin.")
        bmi = st.slider("BMI (kg/m²)", 15.0, 70.0, 32.3, 0.1,
                        help="Body mass index: weight in kg divided by height in metres squared.")
        pedigree = st.slider("Diabetes pedigree function", 0.05, 2.50, 0.37, 0.01,
                             help="A score of diabetes risk based on family history. Higher means more relatives with diabetes.")
        age = st.slider("Age (years)", 21, 81, 29)

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

# ------------------------------------------------------------ Prediction ----
if submitted:
    row = pd.DataFrame(
        [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree, age]],
        columns=FEATURES,
    )
    pred = int(model.predict(row)[0])
    prob = float(model.predict_proba(row)[0, 1])

    st.subheader("Result")
    if pred == 1:
        st.error("**Prediction: Diabetes (positive).** The model classifies this patient as likely to have diabetes.")
    else:
        st.success("**Prediction: No diabetes (negative).** The model classifies this patient as unlikely to have diabetes.")

    m1, m2 = st.columns(2)
    m1.metric("Probability of diabetes", f"{prob:.1%}")
    m2.metric("Probability of no diabetes", f"{1 - prob:.1%}")
    st.progress(prob, text=f"Predicted probability of diabetes: {prob:.1%} (the model predicts diabetes at 50% or above)")

    with st.expander("Values used for this prediction"):
        st.dataframe(row.rename(index={0: "Patient"}).T.rename(columns={"Patient": "Value"}))
