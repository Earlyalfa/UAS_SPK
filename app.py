import streamlit as st
import pandas as pd
import pickle

# Load model
with open("model.pkl", "rb") as f:
    data = pickle.load(f)

model = data["model"]
label_encoder = data["encoder"]

# UI
st.title("📌 Sistem Pendukung Keputusan Status Gizi Anak")
st.write("Aplikasi ini menggunakan metode **KNN** untuk memprediksi status gizi anak berdasarkan data kesehatan.")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    sex = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
    age = st.number_input("Umur (Tahun)", min_value=1, max_value=18, value=7)

with col2:
    height = st.number_input("Tinggi Badan (cm)", min_value=40, max_value=200, value=120)
    weight = st.number_input("Berat Badan (kg)", min_value=5, max_value=100, value=25)

# Convert sex input to numeric (match model)
sex_value = 1 if sex == "Laki-laki" else 0

# Prepare data for prediction
input_data = pd.DataFrame(
    [[age, height, weight, sex_value]],
    columns=["Age", "Height", "Weight", "Sex"]
)

# Button
if st.button("🔍 Prediksi Sekarang"):
    pred = model.predict(input_data)[0]
    result = label_encoder.inverse_transform([pred])[0]

    st.success(f"🎯 Hasil Prediksi Status Gizi Anak: **{result}**")
