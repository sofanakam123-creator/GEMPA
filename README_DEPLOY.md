# Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru, unggah isi deploy_package.zip:
   app.py, seismic_utils.py, seismic_artifacts.joblib, requirements.txt
2. Buka https://share.streamlit.io → New app → pilih repository, branch, dan file utama `app.py`.
3. Di *Advanced settings*, pilih Python 3.13 (sama dengan Colab saat model dilatih).
4. Klik Deploy. Salin URL aplikasi ke halaman judul laporan.

Catatan penting:
- Versi scikit-learn dan numpy di requirements.txt DIKUNCI sama dengan Colab.
  Model .joblib hanya aman dimuat dengan versi yang sama.
- Ukuran seismic_artifacts.joblib: 21.7 MB. Unggah lewat browser GitHub dibatasi 25 MB
  per file; bila lebih besar, gunakan git dari command line (batas 100 MB).
- Uji lokal: pip install -r requirements.txt && streamlit run app.py
- uji_konsistensi.csv: 20 lokasi + hasil prediksi notebook. Prediksi web untuk lokasi yang sama HARUS identik.
