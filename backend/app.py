import streamlit as st
import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "disease_model.pkl")
encoder_path = os.path.join(BASE_DIR, "label_encoder.pkl")

model = joblib.load(model_path)
encoder = joblib.load(encoder_path)
# Symptoms list
symptoms = list(model.feature_names_in_)

st.title("Disease Prediction System")

selected_symptoms = st.multiselect(
    "Select Symptoms",
    symptoms
)

if st.button("Predict Disease"):

    input_data = pd.DataFrame(
        [[0] * len(symptoms)],
        columns=symptoms
    )

    for symptom in selected_symptoms:
        input_data.loc[0, symptom] = 1

    prediction = model.predict(input_data)

    disease = encoder.inverse_transform(prediction)

    st.success(f"Predicted Disease: {disease[0]}")