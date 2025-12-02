import streamlit as st
import pandas as pd
import pickle

# ===================== LOAD MODEL =====================
with open("model.pkl", "rb") as f:
    model, label_encoder = pickle.load(f)

# Ambil fitur yang digunakan saat training model
feature_names = model.feature_names_in_

# ===================== UI =====================
st.title("📌 Sistem Pendukung Keputusan Status Gizi Anak")
st.write("Aplikasi ini menggunakan metode **KNN** untuk memprediksi status gizi anak berdasarkan data kesehatan.")

st.markdown("---")

with st.container():
    
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Umur (Tahun)", 1, 18, 10)
        hemoglobin = st.number_input("Hemoglobin (g/dL)", 5.0, 18.0, 13.5, step=0.1)
        cholesterol = st.number_input("Kolesterol (mg/dL)", 80, 300, 180)

    with col2:
        height = st.number_input("Tinggi Badan (cm)", 40, 200, 140)
        systolic = st.number_input("Sistolik (mmHg)", 70, 160, 110)
        triglyceride = st.number_input("Trigliserida (mg/dL)", 30, 250, 120)

    with col3:
        weight = st.number_input("Berat Badan (Kg)", 5, 120, 35)
        diastolic = st.number_input("Diastolik (mmHg)", 40, 110, 70)
        ldl = st.number_input("LDL (mg/dL)", 30, 200, 100)

st.markdown("---")

col4, col5, col6 = st.columns(3)

with col4:
    fasting_glucose = st.number_input("Gula Darah Puasa (mg/dL)", 50, 200, 90)
    ast = st.number_input("AST (U/L)", 5, 80, 25)

with col5:
    protein_urine = st.selectbox("Protein Urine", ["0", "1", "2", "3"])
    alt = st.number_input("ALT (U/L)", 5, 80, 20)

with col6:
    creatinine = st.number_input("Creatinine (mg/dL)", 0.1, 2.0, 0.8)
    gtp = st.number_input("GTP (U/L)", 5, 100, 30)

st.markdown("---")

# ===================== SHOW DATASET =====================
if st.checkbox("📂 Lihat Dataset"):
    df = pd.read_csv("child_data_rev.csv")
    st.dataframe(df.head())

# ===================== MAPPING INPUT SESUAI MODEL =====================
if st.button("🔍 Analisis Sekarang"):

    # dictionary lengkap sesuai input form
    input_dict = {
        "Age": age,
        "Height": height,
        "Weight": weight,
        "Hemoglobin": hemoglobin,
        "Systolic": systolic,
        "Diastolic": diastolic,
        "Fasting Glucose": fasting_glucose,
        "Cholesterol": cholesterol,
        "Triglyceride": triglyceride,
        "LDL": ldl,
        "AST": ast,
        "ALT": alt,
        "GTP": gtp,
        "Creatinine": creatinine,
        "Protein Urine": int(protein_urine)
    }

    # susun urutan sesuai model
    input_data = pd.DataFrame([[input_dict[col] for col in feature_names]], columns=feature_names)

    # prediksi
    prediction = model.predict(input_data)
    result = label_encoder.inverse_transform(prediction)[0]

    st.success(f"🎯 Prediksi Status Gizi Anak: **{result}**")
