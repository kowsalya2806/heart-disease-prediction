import streamlit as st
import numpy as np
import pickle

# load trained model
model = pickle.load(open("heart_model.pkl","rb"))

st.title("❤️ Heart Disease Prediction System")

st.write("Enter patient details")

age = st.number_input("Age")
sex = st.selectbox("Sex (0 Female, 1 Male)",[0,1])
cp = st.number_input("Chest pain type (0-3)")
trestbps = st.number_input("Blood Pressure")
chol = st.number_input("Cholesterol")
fbs = st.selectbox("Fasting sugar >120 (0 No, 1 Yes)",[0,1])
restecg = st.number_input("Rest ECG (0-2)")
thalach = st.number_input("Max Heart Rate")
exang = st.selectbox("Exercise angina (0 No,1 Yes)",[0,1])
oldpeak = st.number_input("Oldpeak")
slope = st.number_input("Slope (0-2)")
ca = st.number_input("Major vessels (0-3)")
thal = st.number_input("Thal (1-3)")

if st.button("Predict"):

    input_data = np.array([
        age,sex,cp,trestbps,chol,fbs,
        restecg,thalach,exang,oldpeak,
        slope,ca,thal
    ]).reshape(1,-1)

    result = model.predict(input_data)

    if result[0]==1:
        st.error("⚠️ High chance of Heart Disease")
    else:
        st.success("✅ Low chance of Heart Disease")