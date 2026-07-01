import streamlit as st
import numpy as np
import pandas as pd
import joblib

# ==========================================
# 1. KONFIGURASI HALAMAN UTAMA (STREAMLIT)
# ==========================================
st.set_page_config(
    page_title="Simulator Risiko Kegagalan Sistem",
    page_icon="⚙️",
    layout="centered"
)

# Judul Aplikasi Web
st.title("⚙️ Simulator Risiko Kegagalan Sistem")
st.write("Aplikasi ini digunakan untuk memprediksi dan mensimulasikan skor risiko kegagalan mesin secara real-time berdasarkan data sensor.")
st.markdown("---")

# ==========================================
# 2. MODEL LOADING (PRINSIP INFERENCE & PERSISTENSI)
# ==========================================
# Memuat kembali objek model dan scaler dari disk tanpa retraining (Efisiensi Energi)
@st.cache_resource
def muat_arsitektur_ml():
    try:
        model = joblib.load('model_risiko_v1.joblib')
        scaler = joblib.load('scaler_risiko_v1.joblib')
        return model, scaler
    except FileNotFoundError:
        return None, None

loaded_model, loaded_scaler = muat_arsitektur_ml()

# Jika file .joblib tidak ditemukan di folder yang sama
if loaded_model is None or loaded_scaler is None:
    st.error("❌ **Error MLOps (File Not Found):** File `model_risiko_v1.joblib` atau `scaler_risiko_v1.joblib` tidak ditemukan di folder ini. Pastikan Anda sudah meletakkannya di folder yang sama dengan `app.py`.")
else:
    
    # ==========================================
    # 3. FORM INPUT PENGGUNA & DATA SENSOR
    # ==========================================
    st.subheader("📋 Input Parameter Operasional & Sensor")
    
    # Elemen Etika: Mengumpulkan data untuk otentikasi pengerjaan transaksi
    nama_operator = st.text_input("Nama Operator Petugas", value="Budi")
    nik_petugas = st.text_input("NIK Petugas", value="NIK-12345")
    
    # Input fitur numerik untuk model Machine Learning
    col1, col2 = st.columns(2)
    with col1:
        suhu_input = st.number_input("Suhu Mesin (°C)", min_value=0.0, max_value=250.0, value=85.0, step=1.0)
    with col2:
        getaran_input = st.number_input("Getaran Mesin (mm/s)", min_value=0.0, max_value=50.0, value=7.0, step=0.1)

    st.markdown("---")

    # ==========================================
    # 4. MONITORING DATA DRIFT (KESEHATAN MODEL)
    # ==========================================
    # Berdasarkan data training asli: Suhu [60-100], Getaran [2-10]
    # Mengeluarkan peringatan jika input menyimpang jauh dari distribusi data latihan (Prinsip Robustness)
    if suhu_input > 120 or suhu_input < 10 or getaran_input > 15 or getaran_input < 1:
        st.warning("⚠️ **WARNING: Terdeteksi Potensi Data Drift!** Input berada di luar jangkauan data fase pelatihan. Hasil simulasi prediksi mungkin menjadi tidak akurat!")

    # ==========================================
    # 5. ETIKA PRAKTIS: PROSES ANONIMISASI (ANONYMIZATION)
    # ==========================================
    # Fungsi membuang identitas personal (PII) sebelum data masuk ke sistem pemrosesan utama
    def clean_sensitive_data(df_input):
        cols_to_remove = ['Nama_Operator', 'NIK_Petugas']
        df_cleaned = df_input.drop(columns=[c for c in cols_to_remove if c in df_input.columns])
        return df_cleaned

    # Tombol Eksekusi Prediksi Simulator
    if st.button("Jalankan Simulasi Prediksi Risiko"):
        
        # Membungkus data ke DataFrame kotor awal
        raw_input = pd.DataFrame({
            'Nama_Operator': [nama_operator],
            'NIK_Petugas': [nik_petugas],
            'Suhu': [suhu_input],
            'Getaran': [getaran_input]
        })
        
        # Menjalankan pembersihan data sensitif sesuai UU Perlindungan Data Pribadi
        final_input = clean_sensitive_data(raw_input)
        
        # ==========================================
        # 6. INFERENCE PIPELINE (TRANSFORMASI & PREDIKSI)
        # ==========================================
        # Mengubah data sensor baru ke bentuk numpy array [Suhu, Getaran]
        fitur_baru = np.array([[suhu_input, getaran_input]])
        
        # Wajib Scaling data baru menggunakan scaler bawaan fase training
        fitur_baru_scaled = loaded_scaler.transform(fitur_baru)
        
        # Menghitung prediksi skor risiko kegagalan sistem
        skor_risiko = loaded_model.predict(fitur_baru_scaled)[0]
        
        # ==========================================
        # 7. MENAMPILKAN HASIL SIMULASI UTAN
        # ==========================================
        st.success("### 📊 Hasil Analisis Sistem Keamanan")
        
        # Menampilkan Metrik Skor Utama
        st.metric(label="Skor Risiko Kegagalan Sistem", value=f"{skor_risiko:.2f}")
        
        # Interpretasi logika bisnis sederhana berdasarkan hasil skor
        if skor_risiko < 30:
            st.info("💡 **Status Sistem:** Aman dan Stabil. Lanjutkan operasional standar.")
        elif skor_risiko < 70:
            st.warning("⚡ **Status Sistem:** Waspada. Diperlukan inspeksi berkala pada komponen.")
        else:
            st.error("🚨 **Status Sistem:** BAHAYA! Risiko tinggi kegagalan fatal. Hentikan mesin segera!")
            
        # Menampilkan transparansi pembersihan data etika
        with st.expander("🔍 Lihat Log Validasi Data (Etika Anonimisasi)"):
            st.write("Sistem mendeteksi kepatuhan privasi data. Identitas personal operator dihapus otomatis sebelum data dicatat:")
            st.dataframe(final_input)