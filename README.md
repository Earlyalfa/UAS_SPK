# Sistem Pendukung Keputusan Status Gizi Anak (Metode KNN)

Proyek ini adalah aplikasi berbasis web yang digunakan untuk memprediksi status gizi anak berdasarkan data fisik seperti umur, tinggi badan, berat badan, dan jenis kelamin. Dikembangkan menggunakan bahasa pemrograman Python dengan algoritma *K-Nearest Neighbors (KNN)*.

# Fitur Utama
- **Prediksi Cepat:** Mengklasifikasikan status gizi menjadi beberapa kategori (Normal, Stunting, Underweight, Overweight).
- **Antarmuka Streamlit:** UI yang interaktif dan mudah digunakan oleh pengguna awam.
- **Model Akurat:** Menggunakan model machine learning yang dilatih dengan dataset kesehatan anak.

# Struktur Proyek
- `app.py`: File Streamlit untuk antarmuka pengguna.
- `model_training.py`: Melatih model KNN dan menyimpannya ke dalam format `.pkl`.
- `child_data_rev.csv`: Dataset yang digunakan untuk proses pelatihan dan pengujian model.
- `model.pkl`: File model yang sudah dilatih.
- `requirements.txt`: Daftar library Python yang dibutuhkan.

# Menjalankan web app
```
streamlit run app.py
```
