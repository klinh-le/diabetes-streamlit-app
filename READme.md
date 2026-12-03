# Diabetes Risk Predictor Streamlit App

This repository contains a Streamlit web application that predicts diabetes risk using a scikit-learn machine learning classification pipeline trained on the Pima Indians Diabetes dataset.

##  Live Demo
Access the deployed app here: https://diabetes-app-app-6meu2yz3mqnywmtrdpeuis.streamlit.app/

##  Repository Structure
- `classification_app.py`: Main Streamlit app script containing user inputs and model inference.
- `classification_model.joblib`: Trained scikit-learn pipeline (SimpleImputer + StandardScaler + LogisticRegression).
- `requirements.txt`: Python dependencies required for execution and deployment.
- `README.md`: Project documentation and setup instructions.

##  Dataset & Model Details
- **Dataset**: Pima Indians Diabetes dataset (768 records, 8 clinical features).
- **Preprocessing**: Missing values (0s in Glucose, BloodPressure, SkinThickness, Insulin, BMI) imputed via column median; features standardized using `StandardScaler`.
- **Model**: Logistic Regression with `class_weight='balanced'`.
- **Test Set Performance**:
  - **Accuracy**: 73.4%
  - **Recall**: 70.4%
  - **ROC-AUC**: 0.813
