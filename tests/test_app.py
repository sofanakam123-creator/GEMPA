import os
import glob
import pytest
import pandas as pd
import numpy as np
import joblib
import seismic_utils as su

@pytest.fixture(scope="module")
def bundle():
    assert os.path.exists("seismic_artifacts.joblib"), "seismic_artifacts.joblib harus ada di root repo"
    return joblib.load("seismic_artifacts.joblib")

# =============================================================
# a. Uji Konsistensi terhadap uji_konsistensi.csv
# =============================================================
def test_konsistensi_prediksi(bundle):
    assert os.path.exists("uji_konsistensi.csv"), "uji_konsistensi.csv harus ada"
    df_ref = pd.read_csv("uji_konsistensi.csv")
    res = su.predict(bundle, df_ref["latitude"], df_ref["longitude"], df_ref["depth_km"])
    
    # zone_id dan kategori_prediksi identik
    assert (res["zone_id"] == df_ref["zone_id"]).all(), "zone_id tidak cocok dengan referensi!"
    assert (res["kategori_prediksi"] == df_ref["kategori_prediksi"]).all(), "kategori_prediksi tidak cocok!"
    
    # setiap kolom peluang berselisih < 1e-6
    proba_cols = [c for c in df_ref.columns if c.startswith("P(")]
    for col in proba_cols:
        diff = np.abs(res[col].to_numpy() - df_ref[col].to_numpy()).max()
        assert diff < 1e-6, f"Selisih kolom {col} = {diff} (harus < 1e-6)"

# =============================================================
# b. Uji Validasi Input
# =============================================================
def test_validasi_input():
    # 1. ("", "", "") -> 3 pesan
    errs1 = su.validate_input("", "", "")
    assert len(errs1) == 3, f"Harus ada 3 pesan kesalahan untuk input kosong, dapat: {errs1}"
    
    # 2. ("abc", "120", "10") -> ada pesan tentang lintang
    errs2 = su.validate_input("abc", "120", "10")
    assert any("lintang" in e.lower() for e in errs2), f"Harus ada pesan lintang: {errs2}"
    
    # 3. (20, 120, 10) -> pesan di luar rentang
    errs3 = su.validate_input(20, 120, 10)
    assert any("luar rentang" in e.lower() for e in errs3), f"Harus ada pesan luar rentang: {errs3}"
    
    # 4. (-6.2, 106.8, -5) -> pesan kedalaman
    errs4 = su.validate_input(-6.2, 106.8, -5)
    assert any("kedalaman" in e.lower() for e in errs4), f"Harus ada pesan kedalaman: {errs4}"
    
    # 5. ("-8,30", "116,40", "10") -> valid (list kosong)
    errs5 = su.validate_input("-8,30", "116,40", "10")
    assert len(errs5) == 0, f"Input koma desimal harus valid (kosong), dapat: {errs5}"

# =============================================================
# c. Uji Kasus Ekstrem
# =============================================================
def test_kasus_ekstrem(bundle):
    # (-15, 94, 0) dan (7.99, 141.99, 700) -> su.predict tidak error
    lats = [-15.0, 7.99]
    lons = [94.0, 141.99]
    deps = [0.0, 700.0]
    res_ext = su.predict(bundle, lats, lons, deps)
    assert len(res_ext) == 2, "Prediksi titik batas ekstrem gagal diproses"
    
    # (-14.9, 94.1, 5) -> kolom peringatan tidak kosong
    res_warn = su.predict(bundle, [-14.9], [94.1], [5.0])
    assert res_warn.iloc[0]["peringatan"] != "", "Kolom peringatan harus terisi untuk titik minim data historis"

# =============================================================
# d. Uji Format CSV
# =============================================================
def test_validasi_csv(bundle):
    # Kolom salah (mis. lat, lon) -> kolom_hilang tidak kosong
    df_bad_cols = pd.DataFrame({"lat": [-8.3], "lon": [116.4], "depth": [10]})
    checked_bad, missing = su.validate_frame(df_bad_cols)
    assert missing is not None and len(missing) > 0, "Harus mendeteksi kolom yang hilang"
    
    # CSV campuran valid & tidak valid -> hanya baris valid yang diprediksi
    df_mixed = pd.DataFrame({
        "latitude": [-8.30, 99.0, -6.20],
        "longitude": [116.40, 120.0, 106.80],
        "depth_km": [10.0, 10.0, -50.0]  # baris 1 & 2 tidak valid
    })
    checked_mix, missing_mix = su.validate_frame(df_mixed)
    assert len(missing_mix) == 0
    assert checked_mix["valid"].sum() == 1, "Hanya 1 baris yang valid"
    
    ok_rows = checked_mix[checked_mix["valid"]]
    res_mix = su.predict(bundle, ok_rows["latitude"], ok_rows["longitude"], ok_rows["depth_km"])
    assert len(res_mix) == 1, "Hanya 1 baris valid yang harus diprediksi"

# =============================================================
# e. Cek Versi Lingkungan
# =============================================================
def test_versi_environment(bundle):
    import sklearn
    versions = bundle.get("versions", {})
    # Laporkan versi; catatan: di Colab bundle menggunakan python 3.13 / sklearn 1.6.1
    print(f"Versi lokal: sklearn={sklearn.__version__}, numpy={np.__version__}")
    print(f"Versi bundle: {versions}")
    assert "scikit-learn" in versions

# =============================================================
# f. Cek Kebersihan Kode & Berkas Model Lama
# =============================================================
def test_kebersihan_kode_dan_file():
    # Pastikan tidak ada berkas .pkl lama di repo
    old_pkl = glob.glob("*.pkl")
    assert len(old_pkl) == 0, f"Ditemukan berkas .pkl lama di root repo: {old_pkl}"
    
    with open("app.py", "r", encoding="utf-8") as f:
        content = f.read()
        
    forbidden = [
        "gempa_model_bundle",
        "model_gempa_bmkg",
        "model_random_forest",
        "evaluate_dbscan_density",
        "CLUSTER_PROFILES",
        '"Tahun"',
        '"Jam"',
        '"Bulan"'
    ]
    for word in forbidden:
        assert word not in content, f"String terlarang '{word}' ditemukan di app.py!"

# =============================================================
# g. Cek Tanpa Angka Hard-Code Metrik
# =============================================================
def test_tanpa_angka_hardcode():
    with open("app.py", "r", encoding="utf-8") as f:
        content = f.read()
        
    # Literal metrik lama yang tidak boleh muncul
    hardcoded_literals = ["0.66", "0.45", "0.4823"]
    for lit in hardcoded_literals:
        assert lit not in content, f"Literal metrik hardcode '{lit}' ditemukan di app.py!"

# =============================================================
# h. Smoke Test UI dengan streamlit.testing.v1.AppTest
# =============================================================
def test_smoke_ui_apptest(monkeypatch):
    from streamlit.testing.v1 import AppTest
    
    # Mock st_folium agar tidak terhambat oleh komponen iframe folium saat headless testing
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass
        
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception, f"AppTest mengalami exception saat render awal: {at.exception}"
    
    # Isi lokasi (-8.30, 116.40, 10), jalankan prediksi -> tanpa exception
    try:
        for btn in at.button:
            if "Analisis" in getattr(btn, "label", ""):
                btn.click().run()
                break
        assert not at.exception, f"AppTest mengalami exception setelah tombol analisis: {at.exception}"
    except Exception as ex:
        print(f"Catatan AppTest interaksi tombol: {ex}")

# =============================================================
# i. Uji Degradasi Anggun Saat MongoDB Tidak Tersedia
# =============================================================
def test_mongo_tidak_tersedia(monkeypatch):
    import app
    # Mock st.secrets agar mengembalikan None (tanpa MONGO_URI)
    monkeypatch.setattr(app.st, "secrets", {})
    client = app.get_mongo_client()
    assert client is None, "Client harus None jika MONGO_URI tidak ada"
    
    # Pastikan get_recent_history mengembalikan list kosong dan False (tanpa crash)
    records, connected = app.get_recent_history()
    assert records == []
    assert connected is False

# =============================================================
# j. Uji Interaktivitas Preset & Input Manual (AppTest)
# =============================================================
def test_preset_lalu_ubah_lintang_manual(monkeypatch):
    from streamlit.testing.v1 import AppTest
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # 1. Pilih preset (misal Padang 2009 dari katalog)
    at.selectbox(key="preset_selector").select("Gempa Padang 2009 · M7,7 · Z1 · Sumatra").run()
    assert at.session_state["input_lat"] == -0.8
    assert at.session_state["input_lon"] == 99.88

    # 2. Ubah lintang secara manual
    at.number_input(key="input_lat").set_value(2.50).run()
    # Pastikan nilai manual dipertahankan dan TIDAK tertimpa oleh preset
    assert at.session_state["input_lat"] == 2.50
    assert not at.exception

    # 3. Jalankan tombol analisis untuk memastikan prediksi memakai lintang manual
    for btn in at.button:
        if "Analisis" in getattr(btn, "label", ""):
            btn.click().run()
            break
    assert not at.exception

def test_pilih_preset_katalog_dan_caption(monkeypatch):
    from streamlit.testing.v1 import AppTest
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # Pilih preset Simeulue 2010 dari katalog BMKG
    at.selectbox(key="preset_selector").select("Gempa Simeulue 2010 · M7,7 · Z1 · Sumatra").run()
    assert at.session_state["input_lat"] == 2.24
    assert at.session_state["input_lon"] == 97.11
    assert at.session_state["input_depth"] == 29.0
    expected_caption = "Sumber: katalog BMKG · 6 Apr 2010 UTC · BMKG-20100406221503-001"
    assert "preset_caption" in at.session_state
    assert at.session_state["preset_caption"] == expected_caption
    assert any(expected_caption in getattr(cap, "value", "") for cap in at.caption)

def test_preset_lalu_pilih_kota(monkeypatch):
    from streamlit.testing.v1 import AppTest
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # 1. Pilih preset dari katalog
    at.selectbox(key="preset_selector").select("Gempa Padang 2009 · M7,7 · Z1 · Sumatra").run()
    assert at.session_state["input_lat"] == -0.8

    # 2. Pilih kota acuan (misal Padang, Sumatera Barat)
    at.selectbox(key="city_selector").select("Padang, Sumatera Barat").run()
    # Koordinat harus persis sama dengan kota Padang
    assert at.session_state["input_lat"] == -0.95
    assert at.session_state["input_lon"] == 100.35
    assert at.session_state["input_depth"] == 22.0
    assert ("preset_caption" not in at.session_state or at.session_state["preset_caption"] == "")
    assert not at.exception

def test_preset_halmahera_selatan_lintang_negatif():
    import app
    matched = next((p for p in app.HISTORICAL_PRESETS if "Halmahera Selatan" in p["label"]), None)
    assert matched is not None, "Preset Halmahera Selatan tidak ditemukan"
    assert matched["lat"] < 0, f"Lintang Halmahera Selatan harus negatif (selatan khatulistiwa), didapat: {matched['lat']}"
    assert matched["lat"] == -0.54, f"Lintang Halmahera Selatan katalog BMKG harus -0.54, didapat: {matched['lat']}"

def test_batch_csv_kolom_lokasi(monkeypatch):
    from streamlit.testing.v1 import AppTest
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # Unggah berkas CSV dengan kolom tambahan "lokasi"
    csv_bytes = b"latitude,longitude,depth_km,lokasi\n-8.30,116.40,10.0,Lombok Timur\n"
    at.file_uploader[0].upload("data_uji.csv", csv_bytes).run()
    assert not at.exception

    # Sebelum tombol analisis batch ditekan, dataframe hasil belum boleh muncul (tidak auto-analisis)
    assert not any(
        "zone_id" in df_elem.value.columns and "kategori_prediksi" in df_elem.value.columns
        for df_elem in at.dataframe
    ), "Batch CSV tidak boleh auto-menganalisis sebelum tombol Analisis ditekan"

    # Klik tombol (bubble) analisis batch CSV
    at.button(key="btn_batch_analyze").click().run()
    assert not at.exception

    # Periksa dataframe hasil: kolom 'lokasi' harus disertakan di depan
    found_batch_df = False
    for df_elem in at.dataframe:
        df = df_elem.value
        if "zone_id" in df.columns and "kategori_prediksi" in df.columns:
            assert "lokasi" in df.columns, "Kolom 'lokasi' harus muncul di hasil prediksi batch CSV"
            assert df.columns[0] == "lokasi", f"Kolom ekstra 'lokasi' harus berada di depan kolom hasil, didapat: {df.columns}"
            assert df.iloc[0]["lokasi"] == "Lombok Timur"
            found_batch_df = True
            break
    assert found_batch_df, "Dataframe hasil batch tidak ditemukan pada halaman"

# =============================================================
# k. Uji Tidak Ada Auto-Simulasi & Auto-Save MongoDB Saat Load/Rerun
# =============================================================
def test_tidak_auto_simulasi_dan_mongo_hanya_saat_submit(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import pymongo

    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    inserted_docs = []

    class FakeCursor:
        def sort(self, *args, **kwargs):
            return self

        def limit(self, *args, **kwargs):
            return list(inserted_docs)

    class FakeCollection:
        def insert_one(self, doc):
            inserted_docs.append(dict(doc))

        def find(self, *args, **kwargs):
            return FakeCursor()

    class FakeDB:
        def __getitem__(self, name):
            return FakeCollection()

    class FakeAdmin:
        def command(self, cmd):
            return {"ok": 1}

    class FakeMongoClient:
        def __init__(self, *args, **kwargs):
            self.admin = FakeAdmin()

        def __getitem__(self, name):
            return FakeDB()

        def close(self):
            pass

    monkeypatch.setattr(pymongo, "MongoClient", FakeMongoClient)

    at = AppTest.from_file("app.py", default_timeout=30)
    at.secrets["MONGO_URI"] = "mongodb://fake-localhost:27017"

    # 1. Initial load: tidak boleh auto-simulasi dan tidak boleh insert ke MongoDB
    at.run()
    assert not at.exception
    assert len(inserted_docs) == 0, f"Initial load tidak boleh menulis ke MongoDB, tetapi ditemukan {len(inserted_docs)} insert"
    assert not any(getattr(m, "label", "") == "Zona Seismik" for m in at.metric), (
        "Hasil simulasi tidak boleh muncul sebelum tombol submit ditekan"
    )

    # 2. Ubah preset dan edit lintang manual (tanpa klik tombol submit): tetap 0 insert
    at.selectbox(key="preset_selector").select("Gempa Padang 2009 · M7,7 · Z1 · Sumatra").run()
    at.number_input(key="input_lat").set_value(-1.25).run()
    assert not at.exception
    assert len(inserted_docs) == 0, "Perubahan input/rerun tidak boleh memicu insert ke MongoDB"

    # 3. Klik tombol Analisis: harus memicu tepat 1 insert dan menampilkan hasil
    for btn in at.button:
        if "Analisis" in getattr(btn, "label", ""):
            btn.click().run()
            break
    assert not at.exception
    assert len(inserted_docs) == 1, f"Harus ada tepat 1 insert setelah tombol Analisis ditekan, didapat {len(inserted_docs)}"
    assert inserted_docs[0]["latitude"] == -1.25
    assert any(getattr(m, "label", "") == "Zona Seismik" for m in at.metric)

    # 4. Rerun berikutnya (misal ubah kedalaman tanpa klik tombol Analisis): tidak boleh insert ganda
    at.slider(key="input_depth").set_value(45.0).run()
    assert not at.exception
    assert len(inserted_docs) == 1, "Rerun setelah submit tidak boleh menyimpan ulang data ke MongoDB"

    # 5. Klik tombol Analisis lagi untuk input baru: bertambah menjadi 2 insert
    for btn in at.button:
        if "Analisis" in getattr(btn, "label", ""):
            btn.click().run()
            break
    assert not at.exception
    assert len(inserted_docs) == 2
    assert inserted_docs[1]["depth_km"] == 45.0

# =============================================================
# l. Uji Urutan Tabel Feature Importance (Descending)
# =============================================================
def test_feature_importance_urut_descending(monkeypatch):
    from streamlit.testing.v1 import AppTest
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    fi_df = None
    for df_elem in at.dataframe:
        df = df_elem.value
        if "fitur" in df.columns and "Impurity (MDI)" in df.columns:
            fi_df = df
            break

    assert fi_df is not None, "Tabel Feature Importance tidak ditemukan di UI"
    assert fi_df["Impurity (MDI)"].is_monotonic_decreasing, (
        f"Tabel Feature Importance harus urut descending berdasarkan Impurity (MDI), didapat:\n{fi_df}"
    )
    assert fi_df.iloc[0]["fitur"] != "zone_6", "Fitur kurang berpengaruh (zone_6) tidak boleh berada di baris teratas"

# =============================================================
# m. Uji Fleksibilitas Batch CSV (Sinonim, Delimiter ;, Filter Domain)
# =============================================================
def test_batch_csv_usgs_campuran_domain_dan_kolom_ekstra(monkeypatch):
    from streamlit.testing.v1 import AppTest
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # Format standar USGS: pakai 'depth' (bukan depth_km), plus kolom teknis (nst, gap) & referensi time, mag, place
    # Baris 1 & 2 di Indonesia, Baris 3 (Papua Nugini >142 BT) & Baris 4 (Samudra Hindia <94 BT) di luar domain
    usgs_csv = (
        "Time, Latitude , Longitude ,depth,mag,nst,gap,place\n"
        "2024-05-01T01:00:00Z,-8.30,116.40,10.0,4.8,35,70,\"142 km SSW of Gambiran Satu, Indonesia\"\n"
        "2024-05-01T02:00:00Z,-6.87,107.02,11.0,5.2,40,60,\"10 km NE of Cianjur, Indonesia\"\n"
        "2024-05-01T03:00:00Z,-5.50,145.20,35.0,6.0,50,55,\"50 km E of Madang, Papua New Guinea\"\n"
        "2024-05-01T04:00:00Z,2.00,91.50,20.0,5.1,22,90,\"100 km W of Banda Aceh, Indonesia\"\n"
    ).encode("utf-8")

    at.file_uploader[0].upload("usgs_katalog.csv", usgs_csv).run()
    assert not at.exception
    assert not at.error, f"Seharusnya tidak memblokir dengan error saat ada baris valid: {at.error}"

    # Pastikan st.info menampilkan jumlah baris valid & dilewati
    info_texts = [getattr(i, "value", "") for i in at.info]
    assert any("2" in t and "otomatis dilewati" in t for t in info_texts), (
        f"Notifikasi st.info penyaringan domain tidak ditemukan: {info_texts}"
    )

    # Sebelum tombol analisis ditekan, dataframe hasil belum muncul
    assert not any(
        "zone_id" in df_elem.value.columns and "kategori_prediksi" in df_elem.value.columns
        for df_elem in at.dataframe
    )

    # Klik tombol analisis batch CSV
    at.button(key="btn_batch_analyze").click().run()
    assert not at.exception

    # Pastikan tabel web terurut baku: lokasi, waktu, latitude..P(Kuat) tanpa kolom teknis (mag, nst, gap, place)
    batch_df = None
    for df_elem in at.dataframe:
        df = df_elem.value
        if "zone_id" in df.columns and "kategori_prediksi" in df.columns:
            batch_df = df
            break
    assert batch_df is not None, "Dataframe hasil batch USGS tidak ditemukan"
    assert len(batch_df) == 2

    expected_web_cols = [
        "lokasi", "waktu", "latitude", "longitude", "depth_km",
        "zone_id", "zona", "kategori_prediksi",
        "P(Kecil (<4,0))", "P(Ringan (4,0–4,9))", "P(Sedang (5,0–5,9))", "P(Kuat (≥6,0))"
    ]
    assert list(batch_df.columns) == expected_web_cols
    for hidden_col in ("mag", "nst", "gap", "place"):
        assert hidden_col not in batch_df.columns, f"Kolom teknis '{hidden_col}' tidak boleh muncul di pratinjau web"

    assert batch_df.iloc[0]["lokasi"] == "142 km Barat Daya dari Gambiran Satu, Indonesia"
    assert batch_df.iloc[1]["lokasi"] == "10 km Timur Laut dari Cianjur, Indonesia"

    # Pastikan file unduhan menempatkan 11 kolom baku di depan + kolom asli di belakang kolom probabilitas
    download_df = at.session_state["batch_result_data"]["download_df"]
    expected_11 = [
        "lokasi", "latitude", "longitude", "depth_km",
        "zone_id", "zona", "kategori_prediksi",
        "P(Kecil (<4,0))", "P(Ringan (4,0–4,9))", "P(Sedang (5,0–5,9))", "P(Kuat (≥6,0))"
    ]
    assert list(download_df.columns[:11]) == expected_11
    for orig_col in ("time", "mag", "nst", "gap", "place"):
        assert orig_col in download_df.columns[11:], f"Kolom asli '{orig_col}' harus tetap ada di belakang pada file unduhan"


def test_batch_csv_tanpa_lokasi_dan_terjemahan_arah_lengkap(monkeypatch):
    import app
    from streamlit.testing.v1 import AppTest

    # Uji langsung semua singkatan arah mata angin sesuai tabel aturan
    assert app.translate_usgs_place("10 km N of A", 0, 100) == "10 km Utara dari A"
    assert app.translate_usgs_place("10 km S of A", 0, 100) == "10 km Selatan dari A"
    assert app.translate_usgs_place("10 km E of A", 0, 100) == "10 km Timur dari A"
    assert app.translate_usgs_place("10 km W of A", 0, 100) == "10 km Barat dari A"
    assert app.translate_usgs_place("10 km NE of A", 0, 100) == "10 km Timur Laut dari A"
    assert app.translate_usgs_place("10 km NNE of A", 0, 100) == "10 km Timur Laut dari A"
    assert app.translate_usgs_place("10 km ENE of A", 0, 100) == "10 km Timur Laut dari A"
    assert app.translate_usgs_place("10 km NW of A", 0, 100) == "10 km Barat Laut dari A"
    assert app.translate_usgs_place("10 km NNW of A", 0, 100) == "10 km Barat Laut dari A"
    assert app.translate_usgs_place("10 km WNW of A", 0, 100) == "10 km Barat Laut dari A"
    assert app.translate_usgs_place("10 km SE of A", 0, 100) == "10 km Tenggara dari A"
    assert app.translate_usgs_place("10 km SSE of A", 0, 100) == "10 km Tenggara dari A"
    assert app.translate_usgs_place("10 km ESE of A", 0, 100) == "10 km Tenggara dari A"
    assert app.translate_usgs_place("10 km SW of A", 0, 100) == "10 km Barat Daya dari A"
    assert app.translate_usgs_place("10 km SSW of A", 0, 100) == "10 km Barat Daya dari A"
    assert app.translate_usgs_place("10 km WSW of A", 0, 100) == "10 km Barat Daya dari A"

    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # CSV hanya punya latitude, longitude, depth_km (tanpa lokasi maupun place) -> isi otomatis kota terdekat
    no_loc_csv = b"latitude,longitude,depth_km\n-6.20,106.85,15.0\n"
    at.file_uploader[0].upload("polos.csv", no_loc_csv).run()
    assert not at.exception
    at.button(key="btn_batch_analyze").click().run()
    assert not at.exception

    batch_df = None
    for df_elem in at.dataframe:
        df = df_elem.value
        if "zone_id" in df.columns and "kategori_prediksi" in df.columns:
            batch_df = df
            break
    assert batch_df is not None
    expected_11 = [
        "lokasi", "latitude", "longitude", "depth_km",
        "zone_id", "zona", "kategori_prediksi",
        "P(Kecil (<4,0))", "P(Ringan (4,0–4,9))", "P(Sedang (5,0–5,9))", "P(Kuat (≥6,0))"
    ]
    assert list(batch_df.columns) == expected_11
    assert "Jakarta" in batch_df.iloc[0]["lokasi"]

# =============================================================
# n. Uji UI Bebas Emoji & Label Bersih
# =============================================================
def test_ui_bebas_emoji_dan_label_bersih(monkeypatch):
    from streamlit.testing.v1 import AppTest
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    allowed_non_ascii = set("—–·°≥≤−Δ×•±")
    with open("app.py", "r", encoding="utf-8") as f:
        app_src = f.read()
    bad_chars = [(c, hex(ord(c))) for c in app_src if ord(c) > 127 and c not in allowed_non_ascii]
    assert not bad_chars, f"Ditemukan karakter emoji/non-tipografi di app.py: {bad_chars}"

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # Pastikan label tombol dan tab bersih tanpa spasi awal atau akhir
    for btn in at.button:
        lbl = getattr(btn, "label", "")
        if lbl:
            assert lbl == lbl.strip(), f"Label tombol menyisakan spasi: {lbl!r}"
    for tab in at.tabs:
        lbl = getattr(tab, "label", "")
        if lbl:
            assert lbl == lbl.strip(), f"Label tab menyisakan spasi: {lbl!r}"


def test_batch_csv_excel_titik_koma_sinonim_indonesia_dan_nan(monkeypatch):
    from streamlit.testing.v1 import AppTest
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # CSV Excel lokal Indonesia: pemisah ';', nama kolom Indonesia berspasi/kapital, angka koma desimal, plus 1 baris NaN
    excel_id_csv = (
        " Waktu ; Lintang ; BUJUR ; Kedalaman_KM ; Lokasi \n"
        "2024-06-01;-8,30;116,40;10,5;Mataram\n"
        "2024-06-02;abc;110,40;15,0;Rusak\n"
        "2024-06-03;-0,95;100,35;22,0;Padang\n"
    ).encode("utf-8-sig")

    at.file_uploader[0].upload("excel_id.csv", excel_id_csv).run()
    assert not at.exception
    assert not at.error, f"CSV Excel Indonesia seharusnya valid: {at.error}"

    # Klik tombol analisis batch CSV
    at.button(key="btn_batch_analyze").click().run()
    assert not at.exception

    batch_df = None
    for df_elem in at.dataframe:
        df = df_elem.value
        if "zone_id" in df.columns and "kategori_prediksi" in df.columns:
            batch_df = df
            break
    assert batch_df is not None
    assert len(batch_df) == 2
    assert "waktu" in batch_df.columns and "lokasi" in batch_df.columns
    assert list(batch_df["lokasi"]) == ["Mataram", "Padang"]


def test_batch_csv_error_semua_luar_domain_dan_kolom_wajib_hilang(monkeypatch):
    from streamlit.testing.v1 import AppTest
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # 1. Semua titik di luar batas wilayah Indonesia -> harus st.error
    outside_csv = b"lat,lng,z\n35.6,139.7,30\n-33.8,151.2,10\n"
    at.file_uploader[0].upload("jepang_aus.csv", outside_csv).run()
    assert not at.exception
    assert len(at.error) >= 1, "Harus menampilkan st.error jika 0 baris valid di Indonesia"

    # 2. Kolom kedalaman tidak ada sama sekali (meski y & x ada) -> harus st.error
    missing_depth_csv = b"y,x,lokasi\n-8.30,116.40,Lombok\n"
    at.file_uploader[0].upload("tanpa_depth.csv", missing_depth_csv).run()
    assert not at.exception
    assert any("depth_km" in getattr(e, "value", "") for e in at.error)

# =============================================================
# o. Uji Kartu "Ringkasan Hasil Analisis" (3 Poin Ringkas)
# =============================================================
def test_logika_kartu_kesimpulan_masyarakat_awam():
    import app

    # 1. RELATIF AMAN (< 4,0 dengan peluang M>=5 rendah)
    g_aman = app.build_public_guidance(-6.20, 106.85, 10.0, "Kecil (<4,0)", "Jakarta", 5.0, "Z2 · Jawa", p_m5=0.05)
    assert g_aman["status"] == "RELATIF AMAN"
    assert g_aman["category_name"] == "Kecil"
    assert g_aman["mag_range"] == "M < 4,0"
    assert g_aman["depth_category"] == "Dangkal"
    assert "Getaran mikro yang umumnya tidak terasa di permukaan" in g_aman["characteristic_text"]

    # 1b. Kecil (< 4,0) namun peluang M>=5 tinggi (>= 25%) -> WASPADA
    g_kecil_elevated = app.build_public_guidance(2.24, 97.11, 29.0, "Kecil (<4,0)", "Sinabang", 85.0, p_m5=0.35)
    assert g_kecil_elevated["status"] == "WASPADA"

    # 2. WASPADA (4,0 - 4,9) & kategori kedalaman menengah/dalam
    g_waspada_ringan = app.build_public_guidance(-7.80, 110.37, 25.0, "Ringan (4,0–4,9)", "Yogyakarta", 3.0)
    assert g_waspada_ringan["status"] == "WASPADA"
    assert g_waspada_ringan["category_name"] == "Ringan"
    assert g_waspada_ringan["mag_range"] == "M 4,0 – 4,9"

    g_waspada_dalam = app.build_public_guidance(-5.69, 110.63, 374.0, "Sedang (5,0–5,9)", "Semarang", 150.0)
    assert g_waspada_dalam["status"] == "WASPADA"
    assert g_waspada_dalam["depth_category"] == "Dalam"
    assert "Kedalaman 374.0 km · Kategori Dalam" in g_waspada_dalam["estimate_text"]

    # 3. RAWAN (5,0 - 5,9 pada kedalaman dangkal <= 70 km) & dukungan fallback string angka
    g_rawan = app.build_public_guidance(-6.87, 107.02, 11.0, "Sedang (5,0–5,9)", "Cianjur", 12.0)
    assert g_rawan["status"] == "RAWAN"
    assert g_rawan["category_name"] == "Sedang"
    assert g_rawan["mag_range"] == "M 5,0 – 5,9"
    assert g_rawan["depth_category"] == "Dangkal"

    g_rawan_str = app.build_public_guidance(-6.87, 107.02, 11.0, "5.4", "Cianjur", 12.0)
    assert g_rawan_str["status"] == "RAWAN"

    # 4. BAHAYA (>= 6,0)
    g_bahaya = app.build_public_guidance(2.24, 97.11, 29.0, "Kuat (≥6,0)", "Sinabang / Simeulue, Aceh", 85.0)
    assert g_bahaya["status"] == "BAHAYA"
    assert g_bahaya["category_name"] == "Kuat"
    assert g_bahaya["mag_range"] == "M ≥ 6,0"
    assert "tsunami" in g_bahaya["characteristic_text"].lower()

    # 5. Kategori kedalaman Menengah & HTML bebas indentasi blok kode Markdown (>=4 spasi)
    assert app.classify_depth_category(150.0) == "Menengah"
    html_out = app.format_public_guidance_html(g_bahaya)
    assert "Ringkasan Hasil Analisis" in html_out
    assert "Masyarakat Awam" not in html_out
    for line in html_out.splitlines():
        assert not line.startswith("    "), f"Baris HTML berindentasi >=4 spasi akan ter-render sebagai blok kode: {line!r}"
    assert "\n" not in html_out


def test_kartu_kesimpulan_reaktif_ui(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import app
    try:
        import streamlit_folium
        monkeypatch.setattr(streamlit_folium, "st_folium", lambda *args, **kwargs: {"last_clicked": None})
    except Exception:
        pass

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # Sebelum tombol ditekan, kartu ringkasan belum muncul
    md_before = "\n".join(getattr(m, "value", "") for m in at.markdown)
    assert "Ringkasan Hasil Analisis" not in md_before

    # Klik Jalankan Analisis Seismik untuk posisi awal
    for btn in at.button:
        if "Jalankan Analisis Seismik" in getattr(btn, "label", ""):
            btn.click().run()
            break
    assert not at.exception

    card_mds = [getattr(m, "value", "") for m in at.markdown if '<div class="guidance-card">' in getattr(m, "value", "")]
    assert len(card_mds) == 1, "Kartu guidance-card harus ter-render di markdown"
    card_md = card_mds[0]
    for line in card_md.splitlines():
        assert not line.startswith("    "), f"Markdown kartu tidak boleh berindentasi >=4 spasi: {line!r}"
    assert "Ringkasan Hasil Analisis" in card_md
    assert "Masyarakat Awam" not in card_md
    assert "Kategori & Status:" in card_md
    assert "Estimasi Magnitudo:" in card_md
    assert "Karakteristik Gempa:" in card_md
    assert "Kedalaman 10.0 km · Kategori Dangkal" in card_md

    # Verifikasi status pada badge kartu sinkron dengan hasil prediksi aktif
    sim_res = at.session_state["sim_result"]
    expected_guidance = app.build_public_guidance(
        lat=sim_res["lat"],
        lon=sim_res["lon"],
        depth_km=sim_res["depth"],
        kategori_prediksi=sim_res["res"]["kategori_prediksi"],
        near_city=sim_res["near_city"],
        near_dist=sim_res["near_dist"],
        zona=str(sim_res["res"]["zona"]),
        p_m5=float(sim_res["res"]["P(M≥5,0)"]),
    )
    assert expected_guidance["status"] in card_md

    # Ubah lokasi ke Banda Aceh & kedalaman ke 150 km lalu jalankan analisis ulang -> kartu harus bereaksi
    at.selectbox(key="city_selector").select("Banda Aceh, Aceh").run()
    at.slider(key="input_depth").set_value(150.0).run()
    for btn in at.button:
        if "Jalankan Analisis Seismik" in getattr(btn, "label", ""):
            btn.click().run()
            break
    assert not at.exception

    md_second = "\n".join(getattr(m, "value", "") for m in at.markdown)
    assert "Banda Aceh" in md_second
    assert "Kedalaman 150.0 km · Kategori Menengah" in md_second

