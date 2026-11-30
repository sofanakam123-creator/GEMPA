# 🌏 GeoSeismik BMKG — Klasterisasi Zona & Klasifikasi Magnitudo Seismik AI

Aplikasi analitik dan estimasi potensi seismik Indonesia berbasis web (Streamlit), yang mengintegrasikan model Machine Learning hasil siklus metodologi **CRISP-DM** pada **Katalog Gempabumi BMKG 1998–2024** (217.807 kejadian gempa).

Aplikasi ini menggunakan **satu bundle artefak terkalibrasi (`seismic_artifacts.joblib`)** yang sepenuhnya **bebas dari kebocoran data (*data leakage*)**:
- **Klasterisasi 7 Zona Seismik:** Memakai algoritma **K-Means ($k=7$)** spasial 3D (proyeksi kartesius kilometer) dengan stabilitas replikasi ARI tinggi (0,988).
- **Klasifikasi 4 Kategori Magnitudo:** Memakai **Random Forest** murni berbasis parameter spasial, kedalaman hiposenter, jarak sentroid zona, dan densitas historis sel grid tanpa fitur waktu/tanggal.
- **Transparansi Evaluasi:** Seluruh metrik, tabel perbandingan 5 algoritma klasterisasi, uji stabilitas temporal, dan confusion matrix diambil langsung secara dinamis dari bundle tanpa ada angka yang diketik manual.

---

## 🚀 Panduan Menjalankan Secara Lokal

### 1. Prasyarat Lingkungan
Disarankan menggunakan **Python 3.13** (identik dengan lingkungan training Colab) atau Python 3.12/3.14 dengan versi scikit-learn yang sesuai:
```bash
# Opsi membuat environment conda baru (direkomendasikan):
conda create -n gempa-web python=3.13 -y
conda activate gempa-web
```

### 2. Instalasi Dependensi
Pasang seluruh pustaka yang tercantum pada `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Menjalankan Aplikasi
Jalankan aplikasi Streamlit dengan perintah:
```bash
streamlit run app.py
```
atau menggunakan skrip pintas Windows:
- Klik ganda `run_app.bat`, atau
- Jalankan `run_app.ps1` via PowerShell.

Aplikasi akan otomatis terbuka pada peramban web di alamat: `http://localhost:8501`.

---

## ☁️ Panduan Deploy ke Streamlit Community Cloud

1. Pastikan repository GitHub telah diperbarui dengan file utama: `app.py`, `seismic_utils.py`, `seismic_artifacts.joblib`, dan `requirements.txt`.
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan buat aplikasi baru (*New App*).
3. **PENTING — Versi Python:**
   Di menu **Advanced settings**, pilih versi Python **3.13** (sesuai `bundle['versions']['python'] = 3.13.18`).
4. **Konfigurasi MongoDB Secrets (Opsional):**
   Di menu **Settings → Secrets**, masukkan URI basis data MongoDB Atlas Anda:
   ```toml
   MONGO_URI = "mongodb+srv://<username>:<password>@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority"
   ```
   *(Bila tidak diisi, aplikasi tetap berjalan normal secara aman tanpa menyimpan riwayat cloud).*

---

## 🔒 Konfigurasi Kredensial Lokal (`.streamlit/secrets.toml`)

Untuk pengujian fitur riwayat MongoDB secara lokal:
1. Buat berkas `.streamlit/secrets.toml` (pastikan nama file tidak mengandung spasi).
2. Tuliskan kredensial URI MongoDB:
   ```toml
   MONGO_URI = "mongodb+srv://<user>:<password>@cluster.mongodb.net/?retryWrites=true&w=majority"
   ```
3. Berkas ini secara otomatis diabaikan oleh `.gitignore` (`.streamlit/secrets*`) sehingga **tidak akan pernah ter-commit ke GitHub**.

---

## 📂 Struktur Berkas Repositori

```text
├── app.py                                       # Antarmuka utama aplikasi Streamlit (5 Tab)
├── seismic_utils.py                             # Logika matematika spasial 3D, validasi & prediksi resmi
├── seismic_artifacts.joblib                     # SATU bundle artefak model, metrik, profil zona & data sampel
├── uji_konsistensi.csv                          # 20 data pengujian konsistensi matematis notebook vs web
├── requirements.txt                             # Dependensi pustaka Python dengan versi terkunci
├── README.md                                    # Dokumentasi resmi aplikasi web
├── README_DEPLOY.md                             # Panduan singkat deployment cloud
├── README_DATASET.txt                           # Metadata katalog gempa BMKG
├── run_app.bat                                  # Skrip cepat eksekusi Windows Batch
├── run_app.ps1                                  # Skrip cepat eksekusi Windows PowerShell
├── .gitignore                                   # Konfigurasi proteksi berkas rahasia & sampah build
├── .streamlit/
│   └── config.toml                              # Tema antarmuka & pengaturan keamanan server
├── tests/
│   └── test_app.py                              # Pengujian otomatis pytest (9 skenario lolos 100%)
└── arsip/
    ├── gempa_lama.ipynb                         # Notebook eksperimen awal (diarsipkan)
    ├── train_model.py                           # Skrip pemodelan lama (diarsipkan)
    └── RC_Boundaries.csv                        # Batas poligon lama (diarsipkan)
```

---

## ⚠️ Disclaimer Akademik
Aplikasi ini merupakan **prototipe riset akademik**. Estimasi probabilitas dan zona menggambarkan pola distribusi statistik historis hiposenter gempa bumi Indonesia periode 1998–2024, **BUKAN** instrumen peramal waktu, tanggal, atau besaran pasti terjadinya gempa berikutnya.
