"""
app.py
Aplikasi Web: GeoSeismik BMKG — Klasterisasi Zona Seismik & Estimasi Magnitudo Gempa Indonesia.
Berdasarkan Katalog Gempabumi BMKG 1998–2024 & Siklus Metodologi CRISP-DM.
"""
import os
import re
import html
import math
import io
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import folium
from streamlit_folium import st_folium
import requests
import altair as alt
import seismic_utils as su
from preset_gempa_katalog import HISTORICAL_PRESETS

# -------------------------------------------------------------
# 1. KONFIGURASI HALAMAN & TEMA STREAMLIT
# -------------------------------------------------------------
st.set_page_config(
    page_title="GeoSeismik BMKG — Klasterisasi & Klasifikasi AI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling CSS Modern
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: white;
        padding: 24px 30px;
        border-radius: 16px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(15, 23, 42, 0.08);
    }
    
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        background: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 700;
    }
    
    .card-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        margin-bottom: 16px;
    }
    
    .impact-card {
        padding: 14px 18px;
        border-radius: 12px;
        border: 1px solid transparent;
        margin-bottom: 12px;
    }

    .guidance-card {
        background: #FFFFFF;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        border-radius: 14px;
        padding: 20px 22px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
        margin-top: 16px;
        margin-bottom: 12px;
        width: 100%;
        box-sizing: border-box;
        overflow-wrap: break-word;
        word-break: break-word;
    }

    .guidance-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        padding-bottom: 12px;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 14px;
    }

    .guidance-title {
        margin: 0 !important;
        padding: 0 !important;
        font-size: 16px !important;
        font-weight: 800 !important;
        color: #0F172A !important;
        line-height: 1.35 !important;
        letter-spacing: -0.2px;
    }

    .guidance-badge {
        display: inline-flex;
        align-items: center;
        padding: 5px 14px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 0.4px;
        border: 1px solid transparent;
        white-space: nowrap;
    }

    .guidance-section {
        margin-bottom: 12px;
    }

    .guidance-section-title {
        font-size: 13.5px;
        font-weight: 700;
        color: #0F172A !important;
        margin-bottom: 4px;
    }

    .guidance-text {
        margin: 0 !important;
        font-size: 13.5px;
        line-height: 1.6;
        color: #1E293B !important;
    }

    .guidance-list {
        margin: 4px 0 0 0 !important;
        padding-left: 20px;
        font-size: 13.5px;
        line-height: 1.65;
        color: #1E293B !important;
    }

    .guidance-list li {
        margin-bottom: 4px;
        color: #1E293B !important;
    }

    .guidance-tsunami {
        margin-top: 10px;
        margin-bottom: 12px;
        padding: 10px 14px;
        border-radius: 10px;
        background: #FEF2F2;
        border: 1px solid #FECACA;
        color: #991B1B !important;
        font-size: 13px;
        font-weight: 600;
        line-height: 1.5;
    }

    .guidance-footer {
        margin-top: 12px;
        padding-top: 10px;
        border-top: 1px dashed #CBD5E1;
        font-size: 12px;
        color: #475569 !important;
        line-height: 1.5;
    }
    
    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #10B981;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
        animation: pulse 1.8s infinite;
    }
    
    @keyframes pulse {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    
    div.stButton > button:first-child {
        border-radius: 10px;
        font-weight: 700;
        transition: all 0.2s ease;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #F1F5F9;
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0F172A !important;
        color: #FFFFFF !important;
    }
    
    /* Mencegah nama zona dan kategori terpotong di st.metric */
    [data-testid="stMetricValue"] {
        white-space: normal !important;
        word-break: break-word !important;
        overflow-wrap: break-word !important;
        text-overflow: unset !important;
        font-size: 1.35rem !important;
        line-height: 1.3 !important;
    }
    [data-testid="stMetricValue"] > div {
        white-space: normal !important;
        word-break: break-word !important;
        overflow-wrap: break-word !important;
        text-overflow: unset !important;
    }
    [data-testid="stMetricLabel"] {
        white-space: normal !important;
        overflow-wrap: break-word !important;
        font-size: 0.95rem !important;
    }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# 2. PEMUATAN ARTEFAK MODEL SEISMIK (SINGLE SOURCE OF TRUTH)
# -------------------------------------------------------------
ARTIFACTS_FILE = "seismic_artifacts.joblib"

@st.cache_resource(show_spinner="Memuat bundle model seismik bebas data leakage...")
def load_bundle():
    if not os.path.exists(ARTIFACTS_FILE):
        st.error(f"Berkas bundle `{ARTIFACTS_FILE}` tidak ditemukan di direktori root aplikasi!")
        st.stop()
    try:
        return joblib.load(ARTIFACTS_FILE)
    except Exception as e:
        st.error(f"Gagal memuat bundle `{ARTIFACTS_FILE}`: {e}")
        st.stop()

art = load_bundle()
profile_df = pd.DataFrame(art["zone_profile"])
zone_colors = art["zone_colors"]
map_pts = pd.DataFrame(art["map_sample"])
map_pts["color"] = map_pts["zone"].map(lambda z: zone_colors.get(int(z), "#94A3B8"))

# -------------------------------------------------------------
# 3. BASIS DATA KOTA & PRESET HISTORIS INDONESIA
# -------------------------------------------------------------
INDONESIA_CITIES = [
    {"name": "Sabang, Aceh", "lat": 5.89, "lon": 95.32, "depth": 15.0},
    {"name": "Banda Aceh, Aceh", "lat": 5.55, "lon": 95.32, "depth": 12.0},
    {"name": "Medan, Sumatera Utara", "lat": 3.59, "lon": 98.67, "depth": 20.0},
    {"name": "Sibolga, Sumatera Utara", "lat": 1.74, "lon": 98.78, "depth": 25.0},
    {"name": "Sinabang / Simeulue, Aceh", "lat": 2.48, "lon": 96.38, "depth": 25.0},
    {"name": "Padang, Sumatera Barat", "lat": -0.95, "lon": 100.35, "depth": 22.0},
    {"name": "Bukittinggi, Sumatera Barat", "lat": -0.30, "lon": 100.37, "depth": 10.0},
    {"name": "Pekanbaru, Riau", "lat": 0.51, "lon": 101.447, "depth": 15.0},
    {"name": "Jambi, Jambi", "lat": -1.61, "lon": 103.61, "depth": 15.0},
    {"name": "Bengkulu, Bengkulu", "lat": -3.80, "lon": 102.26, "depth": 25.0},
    {"name": "Palembang, Sumatera Selatan", "lat": -2.99, "lon": 104.76, "depth": 15.0},
    {"name": "Bandar Lampung, Lampung", "lat": -5.43, "lon": 105.26, "depth": 20.0},
    {"name": "Selat Sunda / Banten", "lat": -6.95, "lon": 105.25, "depth": 15.0},
    {"name": "Serang, Banten", "lat": -6.12, "lon": 106.15, "depth": 14.0},
    {"name": "Jakarta, DKI Jakarta", "lat": -6.20, "lon": 106.85, "depth": 15.0},
    {"name": "Bogor, Jawa Barat", "lat": -6.59, "lon": 106.79, "depth": 15.0},
    {"name": "Sukabumi, Jawa Barat", "lat": -6.92, "lon": 106.92, "depth": 22.0},
    {"name": "Cianjur, Jawa Barat", "lat": -6.82, "lon": 107.14, "depth": 10.0},
    {"name": "Bandung, Jawa Barat", "lat": -6.91, "lon": 107.61, "depth": 12.0},
    {"name": "Cirebon, Jawa Barat", "lat": -6.72, "lon": 108.56, "depth": 15.0},
    {"name": "Semarang, Jawa Tengah", "lat": -6.99, "lon": 110.42, "depth": 12.0},
    {"name": "Salatiga, Jawa Tengah", "lat": -7.33, "lon": 110.50, "depth": 12.0},
    {"name": "Surakarta / Solo, Jawa Tengah", "lat": -7.57, "lon": 110.82, "depth": 15.0},
    {"name": "Cilacap, Jawa Tengah", "lat": -7.72, "lon": 109.01, "depth": 25.0},
    {"name": "Yogyakarta, DI Yogyakarta", "lat": -7.80, "lon": 110.37, "depth": 15.0},
    {"name": "Bantul, DI Yogyakarta", "lat": -7.89, "lon": 110.33, "depth": 10.0},
    {"name": "Surabaya, Jawa Timur", "lat": -7.25, "lon": 112.75, "depth": 10.0},
    {"name": "Malang, Jawa Timur", "lat": -7.98, "lon": 112.63, "depth": 20.0},
    {"name": "Banyuwangi, Jawa Timur", "lat": -8.22, "lon": 114.37, "depth": 22.0},
    {"name": "Denpasar, Bali", "lat": -8.67, "lon": 115.21, "depth": 20.0},
    {"name": "Mataram, Lombok, NTB", "lat": -8.58, "lon": 116.12, "depth": 15.0},
    {"name": "Sumbawa Besar, NTB", "lat": -8.50, "lon": 117.43, "depth": 20.0},
    {"name": "Bima, NTB", "lat": -8.46, "lon": 118.73, "depth": 25.0},
    {"name": "Labuan Bajo, NTT", "lat": -8.50, "lon": 119.88, "depth": 20.0},
    {"name": "Kupang, NTT", "lat": -10.18, "lon": 123.61, "depth": 30.0},
    {"name": "Pontianak, Kalimantan Barat", "lat": -0.02, "lon": 109.33, "depth": 10.0},
    {"name": "Palangkaraya, Kalimantan Tengah", "lat": -2.21, "lon": 113.92, "depth": 10.0},
    {"name": "Banjarmasin, Kalimantan Selatan", "lat": -3.32, "lon": 114.59, "depth": 10.0},
    {"name": "Balikpapan, Kalimantan Timur", "lat": -1.26, "lon": 116.83, "depth": 12.0},
    {"name": "Samarinda, Kalimantan Timur", "lat": -0.50, "lon": 117.15, "depth": 10.0},
    {"name": "Makassar, Sulawesi Selatan", "lat": -5.15, "lon": 119.43, "depth": 15.0},
    {"name": "Mamuju, Sulawesi Barat", "lat": -2.67, "lon": 118.89, "depth": 18.0},
    {"name": "Palu, Sulawesi Tengah", "lat": -0.90, "lon": 119.87, "depth": 10.0},
    {"name": "Kendari, Sulawesi Tenggara", "lat": -3.97, "lon": 122.52, "depth": 15.0},
    {"name": "Gorontalo, Gorontalo", "lat": 0.54, "lon": 123.06, "depth": 30.0},
    {"name": "Manado, Sulawesi Utara", "lat": 1.47, "lon": 124.84, "depth": 35.0},
    {"name": "Ambon, Maluku", "lat": -3.69, "lon": 128.18, "depth": 15.0},
    {"name": "Tual, Maluku", "lat": -5.63, "lon": 132.75, "depth": 35.0},
    {"name": "Ternate, Maluku Utara", "lat": 0.79, "lon": 127.38, "depth": 25.0},
    {"name": "Sorong, Papua Barat Daya", "lat": -0.87, "lon": 131.25, "depth": 18.0},
    {"name": "Manokwari, Papua Barat", "lat": -0.86, "lon": 134.06, "depth": 20.0},
    {"name": "Nabire, Papua Tengah", "lat": -3.37, "lon": 135.48, "depth": 18.0},
    {"name": "Jayapura, Papua", "lat": -2.54, "lon": 140.72, "depth": 15.0},
    {"name": "Merauke, Papua Selatan", "lat": -8.49, "lon": 140.40, "depth": 15.0}
]

# Preset Gempa Historis diimpor dari katalog BMKG (preset_gempa_katalog.py)
# HISTORICAL_PRESETS sudah diimpor di atas via: from preset_gempa_katalog import HISTORICAL_PRESETS

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0)**2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

def find_nearest_city(lat: float, lon: float):
    best_dist = float("inf")
    best_name = "Perairan / Luar Wilayah Kota Utama"
    for c in INDONESIA_CITIES:
        d = haversine_distance(lat, lon, c["lat"], c["lon"])
        if d < best_dist:
            best_dist = d
            best_name = c["name"]
    return best_name, round(best_dist, 1)


def classify_depth_category(depth_km: float) -> str:
    """Klasifikasikan kedalaman gempa (km) menjadi istilah yang mudah dipahami awam."""
    d = float(depth_km)
    if d <= 70.0:
        return "Dangkal (≤ 70 km)"
    if d <= 300.0:
        return "Menengah (71–300 km)"
    return "Dalam (> 300 km)"


def build_public_guidance(
    lat: float,
    lon: float,
    depth_km: float,
    kategori_prediksi: str,
    near_city: str,
    near_dist: float,
    zona: str = "",
    p_m5: float | None = None,
    magnitudo: float | None = None,
    is_coastal_or_sea: bool | None = None,
) -> dict:
    """Terjemahkan parameter teknis hasil analisis menjadi panduan siap pakai untuk masyarakat awam."""
    d = float(depth_km)
    depth_cat = classify_depth_category(d)

    if magnitudo is not None:
        m_val = float(magnitudo)
        if m_val < 4.0:
            mag_tier = 0
        elif m_val < 5.0:
            mag_tier = 1
        elif m_val < 6.0:
            mag_tier = 2
        else:
            mag_tier = 3
        mag_desc = f"magnitudo M {m_val:.1f} ({kategori_prediksi})"
    else:
        kat_str = str(kategori_prediksi).strip()
        kat_norm = kat_str.lower()
        if kat_str == su.MAG_LABELS[0] or "kecil" in kat_norm or "<4" in kat_norm or "< 4" in kat_norm:
            mag_tier = 0
        elif kat_str == su.MAG_LABELS[3] or "kuat" in kat_norm or "≥6" in kat_norm or "≥ 6" in kat_norm or ">=6" in kat_norm:
            mag_tier = 3
        elif kat_str == su.MAG_LABELS[2] or "sedang" in kat_norm or "5,0" in kat_norm or "5.0" in kat_norm:
            mag_tier = 2
        elif kat_str == su.MAG_LABELS[1] or "ringan" in kat_norm or "4,0" in kat_norm or "4.0" in kat_norm:
            mag_tier = 1
        else:
            parsed_m = su.to_float(kat_str)
            if np.isfinite(parsed_m):
                if parsed_m < 4.0:
                    mag_tier = 0
                elif parsed_m < 5.0:
                    mag_tier = 1
                elif parsed_m < 6.0:
                    mag_tier = 2
                else:
                    mag_tier = 3
            else:
                mag_tier = 0
        mag_desc = f"kategori magnitudo paling umum {kat_str}"

    p_m5_val = float(p_m5) if p_m5 is not None and np.isfinite(float(p_m5)) else None
    elevated_m5_risk = p_m5_val is not None and p_m5_val >= 0.25

    # Penentuan 4 Tingkat Status Kesiapsiagaan (sinkron dengan kategori & peluang M>=5,0)
    tsunami_warning = ""
    if mag_tier == 0 and not elevated_m5_risk:
        status = "RELATIF AMAN"
        badge_style = {"text": "#065F46", "bg": "#ECFDF5", "border": "#10B981"}
        status_note = "Getaran mikro, sering tidak terasa dan tidak merusak bangunan."
        impact_text = (
            "Pada tingkat ini, getaran umumnya sangat lemah atau bahkan tidak terasa oleh warga di permukaan, "
            "dan tidak menimbulkan kerusakan pada rumah maupun bangunan. Meski demikian, tetap biasakan kesiapsiagaan dasar."
        )
        actions = [
            "Tetap tenang dan lanjutkan aktivitas sehari-hari secara normal.",
            "Pastikan benda berat di rak tinggi atau lemari tertata rapi sebagai kebiasaan kesiapsiagaan rumah tangga.",
            "Tetap ikuti informasi dan pembaruan resmi dari BMKG."
        ]
    elif mag_tier == 1 or (mag_tier == 2 and d > 70.0) or (mag_tier == 0 and elevated_m5_risk):
        status = "WASPADA"
        badge_style = {"text": "#92400E", "bg": "#FFFBEB", "border": "#F59E0B"}
        if mag_tier == 0 and elevated_m5_risk:
            status_note = (
                f"Gempa dominan tergolong kecil, namun peluang historis gempa merusak (M ≥ 5,0) di lokasi ini "
                f"cukup signifikan ({p_m5_val:.1%})."
            )
            impact_text = (
                "Sebagian besar kejadian historis di titik ini berupa getaran lemah, tetapi potensi gempa terasa hingga merusak ringan tetap ada. "
                "Warga disarankan menjaga kerapian perabotan tinggi dan mengenali jalur evakuasi rumah."
            )
        else:
            status_note = "Guncangan terasa nyata di dalam ruangan dan menggoyangkan benda tergantung, namun umumnya belum merusak bangunan permanen."
            if d > 70.0:
                depth_impact = (
                    "Karena pusat gempa berada cukup dalam di bawah permukaan bumi, energi getarannya lebih menyebar luas "
                    "sehingga terasa di area yang lebar tetapi tidak sekuat gempa dangkal pada kekuatan yang sama."
                )
            else:
                depth_impact = (
                    "Karena kedalaman gempa termasuk dangkal, getaran dapat terasa cukup jelas oleh warga di dalam rumah "
                    "dan membuat lampu gantung, jendela, atau barang ringan bergetar."
                )
            impact_text = (
                f"Warga di sekitar lokasi dapat merasakan guncangan nyata di dalam ruangan, namun umumnya belum merusak struktur bangunan permanen. {depth_impact}"
            )
        actions = [
            "Tetap tenang dan hindari kepanikan atau berlari tergesa-gesa di tangga.",
            "Jauhi kaca jendela, cermin, lemari tinggi tanpa pengaman, atau benda gantung yang mudah jatuh.",
            "Periksa sekilas kondisi rumah setelah getaran berhenti dan ikuti pengumuman resmi BMKG."
        ]
    elif mag_tier == 2 and d <= 70.0:
        status = "RAWAN"
        badge_style = {"text": "#9A3412", "bg": "#FFF7ED", "border": "#F97316"}
        status_note = "Guncangan kuat di permukaan, berisiko meretakkan dinding atau merusak bangunan non-permanen."
        impact_text = (
            "Kombinasi kekuatan menengah dan kedalaman yang dangkal membuat guncangan terasa kuat di permukaan. "
            "Barang-barang di rak dapat terjatuh, dinding rumah berpotensi retak ringan, dan bangunan non-permanen atau tua berisiko mengalami kerusakan."
        )
        actions = [
            "Segera berlindung di bawah meja yang kokoh (Drop, Cover, Hold On) serta lindungi kepala dan leher dengan lengan atau bantal.",
            "Jauhi kaca jendela, dinding retak, rak tinggi, serta jangan gunakan lift.",
            "Setelah guncangan berhenti, keluarlah dengan tertib menuju titik kumpul terbuka yang jauh dari bangunan dan kabel listrik."
        ]
    else:
        status = "BAHAYA"
        badge_style = {"text": "#991B1B", "bg": "#FEF2F2", "border": "#EF4444"}
        status_note = "Guncangan sangat kuat dan berisiko menimbulkan kerusakan berat."
        depth_detail = (
            "Kedalaman yang dangkal (≤ 70 km) menyebabkan pelepasan energi di permukaan terasa sangat kuat dan berpotensi merusak bangunan."
            if d <= 70.0
            else "Meskipun pusat gempa cukup dalam, energi gempanya sangat besar sehingga guncangan keras tetap terasa luas di permukaan."
        )
        impact_text = (
            f"Guncangan terasa sangat kuat oleh masyarakat, benda berat dapat bergeser atau jatuh, dan berisiko menimbulkan kerusakan berat pada bangunan serta infrastruktur. {depth_detail}"
        )
        in_sea_or_coast = is_coastal_or_sea if is_coastal_or_sea is not None else (float(near_dist) >= 15.0)
        if d <= 70.0 and in_sea_or_coast:
            tsunami_warning = (
                "Peringatan Potensi Tsunami: Gempa berkekuatan ≥ 6,0 pada kedalaman dangkal (≤ 70 km) di wilayah perairan/lepas pantai "
                "berpotensi memicu tsunami. Warga di kawasan pesisir wajib segera menjauhi pantai menuju dataran tinggi."
            )
        actions = [
            "Segera berlindung dari potensi reruntuhan saat guncangan berlangsung, lindungi kepala, dan jauhi bangunan bertingkat maupun tiang listrik.",
            "Begitu guncangan mereda, segera keluar dan mengungsi ke lapangan terbuka yang aman dari risiko gempa susulan.",
            "Jika berada di wilayah pesisir saat guncangan kuat/lama atau gempa laut dangkal, segera mengungsi ke dataran tinggi tanpa menunggu air laut surut, dan ikuti arahan resmi BMKG/BNPB."
        ]

    if p_m5_val is not None and p_m5_val >= 0.20 and mag_tier < 2 and not (mag_tier == 0 and elevated_m5_risk):
        impact_text += (
            f" Catatan tambahan: wilayah ini tetap memiliki peluang historis sebesar {p_m5_val:.1%} "
            "untuk mengalami gempa kategori merusak (M ≥ 5,0), sehingga standar bangunan tahan gempa tetap dianjurkan."
        )

    loc_label = f"sekitar {near_city} (±{float(near_dist):.1f} km)" if near_city else "lokasi simulasi"
    zona_part = f" dalam {zona}" if zona else ""
    p_m5_part = f" dengan peluang historis M ≥ 5,0 sebesar {p_m5_val:.1%}" if p_m5_val is not None else ""
    summary_text = (
        f"Analisis titik koordinat ({float(lat):.2f}°, {float(lon):.2f}°) di {loc_label}{zona_part} "
        f"menunjukkan pola historis {mag_desc}{p_m5_part}. "
        f"Titik gempa berada pada kedalaman {d:.1f} km yang tergolong kategori {depth_cat}."
    )

    disclaimer_text = (
        "Catatan: Informasi ini disusun untuk edukasi dan panduan kesiapsiagaan masyarakat berdasarkan pola historis, "
        "bukan peramal waktu kejadian gempa. Selalu rujuk informasi dan peringatan resmi dari BMKG dan BNPB."
    )

    return {
        "status": status,
        "badge_style": badge_style,
        "status_note": status_note,
        "depth_category": depth_cat,
        "summary_text": summary_text,
        "impact_text": impact_text,
        "tsunami_warning": tsunami_warning,
        "actions": actions,
        "disclaimer_text": disclaimer_text,
    }


def format_public_guidance_html(guidance: dict) -> str:
    """Bangun HTML kartu panduan tanpa indentasi baris agar tidak dianggap blok kode Markdown."""
    bs = guidance["badge_style"]
    status_esc = html.escape(guidance["status"])
    note_esc = html.escape(guidance["status_note"])
    summary_esc = html.escape(guidance["summary_text"])
    impact_esc = html.escape(guidance["impact_text"])
    disclaimer_esc = html.escape(guidance["disclaimer_text"])
    tsunami_html = (
        f'<div class="guidance-tsunami">{html.escape(guidance["tsunami_warning"])}</div>'
        if guidance["tsunami_warning"]
        else ""
    )
    actions_html = "".join(f"<li>{html.escape(item)}</li>" for item in guidance["actions"])

    return "".join([
        '<div class="guidance-card">',
        '<div class="guidance-header">',
        '<h4 class="guidance-title">Kesimpulan & Panduan untuk Masyarakat Awam</h4>',
        f'<span class="guidance-badge" style="color: {bs["text"]}; background: {bs["bg"]}; border-color: {bs["border"]};">{status_esc}</span>',
        '</div>',
        f'<p class="guidance-text" style="margin-bottom: 12px !important; font-weight: 600; color: {bs["text"]} !important;">{note_esc}</p>',
        tsunami_html,
        '<div class="guidance-section">',
        '<div class="guidance-section-title">Ringkasan Data Kejadian</div>',
        f'<p class="guidance-text">{summary_esc}</p>',
        '</div>',
        '<div class="guidance-section">',
        '<div class="guidance-section-title">Apa Artinya bagi Warga Sekitar?</div>',
        f'<p class="guidance-text">{impact_esc}</p>',
        '</div>',
        '<div class="guidance-section">',
        '<div class="guidance-section-title">Apa yang Harus Dilakukan?</div>',
        f'<ul class="guidance-list">{actions_html}</ul>',
        '</div>',
        f'<div class="guidance-footer">{disclaimer_esc}</div>',
        '</div>',
    ])


def render_public_guidance_card(guidance: dict) -> None:
    """Tampilkan kartu Kesimpulan & Panduan untuk Masyarakat Awam pada UI Streamlit."""
    st.markdown(format_public_guidance_html(guidance), unsafe_allow_html=True)

# -------------------------------------------------------------
# 4. KONEKSI & LOG SIMULASI MONGODB ATLAS (OPSIONAL)
# -------------------------------------------------------------
def get_mongo_client():
    try:
        mongo_uri = st.secrets.get("MONGO_URI")
        if not mongo_uri:
            return None
        from pymongo import MongoClient
        import certifi
        client = MongoClient(
            mongo_uri,
            tlsCAFile=certifi.where(),
            serverSelectionTimeoutMS=2500,
            connectTimeoutMS=2500
        )
        client.admin.command("ping")
        return client
    except Exception:
        return None

def save_simulation(record):
    client = get_mongo_client()
    if client is not None:
        try:
            db = client["gempa_db"]
            col = db["simulations"]
            col.insert_one(record)
            client.close()
        except Exception:
            pass

def get_recent_history(limit=10):
    client = get_mongo_client()
    if client is None:
        return [], False
    try:
        db = client["gempa_db"]
        col = db["simulations"]
        docs = list(col.find({}, {"_id": 0}).sort("waktu_wib", -1).limit(limit))
        client.close()
        return docs, True
    except Exception:
        return [], False

# -------------------------------------------------------------
# 5. HEADER APLIKASI & DISCLAIMER PERMANEN
# -------------------------------------------------------------
header_html = f"""
<div class="main-header">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">
        <div>
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 6px;">
                <h1 style="margin: 0; font-size: 24px; font-weight: 800; letter-spacing: -0.5px;">GeoSeismik BMKG</h1>
                <span class="status-badge"><span class="pulse-dot"></span> MODEL TERKALIBRASI</span>
            </div>
            <p style="margin: 0; color: #94A3B8; font-size: 14px; font-weight: 500;">
                Klasterisasi Zona Seismik ({art['clustering_model_name']} {art['clustering_params']}) & Klasifikasi Kategori Magnitudo (Random Forest)
            </p>
        </div>
        <div style="text-align: right;">
            <div style="font-size: 12px; color: #94A3B8;">Katalog BMKG 1998–2024</div>
            <div style="font-size: 12px; color: #38BDF8; font-weight: 600;">Dibuat: {art['created_utc']}</div>
        </div>
    </div>
</div>
"""
st.markdown(header_html, unsafe_allow_html=True)

# DISCLAIMER PERMANEN (WAJIB SESUAI ATURAN NOMOR 9)
st.warning(
    "**Prototipe akademik.** Hasil menggambarkan **pola historis** di lokasi tersebut, "
    "**BUKAN** prediksi kapan atau seberapa besar gempa berikutnya."
)

# -------------------------------------------------------------
# 6. SIDEBAR: METRIK UTAMA MODEL
# -------------------------------------------------------------
with st.sidebar:
    st.header("Ringkasan Model")
    mc = art["metrics"]["clustering"]
    mk = art["metrics"]["classification"]
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.metric("Silhouette Zona", f"{mc['silhouette']:.3f}", help="Kualitas pemisahan spasial 3D")
    with col_s2:
        st.metric("Stabilitas ARI", f"{mc['ari_mean']:.3f}", help="Konsistensi klaster antarreplikasi")
        
    col_s3, col_s4 = st.columns(2)
    with col_s3:
        st.metric("Macro-F1", f"{mk['Macro-F1']:.3f}", help="Metrik utama klasifikasi multikelas tak seimbang")
    with col_s4:
        st.metric("Recall M ≥ 5", f"{mk['Recall M≥5']:.3f}", help="Sensitivitas deteksi gempa merusak")
        
    st.divider()
    st.markdown("**Batasan Domain Input:**")
    st.caption("• **Lintang:** −15.0° s.d. 8.0° LU/LS\n• **Bujur:** 94.0° s.d. 142.0° BT\n• **Kedalaman:** 0.0 s.d. 700.0 km")
    st.caption(f"Versi Lingkungan: Python {art['versions']['python']} · Scikit-learn {art['versions']['scikit-learn']}")

# -------------------------------------------------------------
# 7. STRUKTUR 5 TAB UTAMA APLIKASI
# -------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Simulasi & Peta",
    "Analisis Batch CSV",
    "Profil Zona",
    "Performa Model",
    "Panduan & Kamus Data"
])

# =============================================================
# TAB 1 — SIMULASI & PETA SEISMIK
# =============================================================
with tab1:
    col_inp, col_res = st.columns([5, 7])
    
    # 1. Inisialisasi State Awal sebelum widget dibuat
    if "input_lat" not in st.session_state:
        st.session_state["input_lat"] = -8.30
    if "input_lon" not in st.session_state:
        st.session_state["input_lon"] = 116.40
    if "input_depth" not in st.session_state:
        st.session_state["input_depth"] = 10.0
    if "last_applied_click" not in st.session_state:
        st.session_state["last_applied_click"] = None
        
    # 2. Terapkan pending_click jika ada SEBELUM widget input dibuat, lalu hapus
    if "pending_click" in st.session_state and st.session_state["pending_click"] is not None:
        p_click = st.session_state.pop("pending_click")
        st.session_state["input_lat"] = float(p_click[0])
        st.session_state["input_lon"] = float(p_click[1])
        st.session_state["last_applied_click"] = p_click
        st.session_state["preset_caption"] = ""

    # 3. Callback on_change agar preset & kota hanya mengisi koordinat SEKALI saat pilihan berganti
    def on_preset_change():
        sel = st.session_state.get("preset_selector")
        if sel and sel != HISTORICAL_PRESETS[0]["label"]:
            matched = next((p for p in HISTORICAL_PRESETS if p["label"] == sel), None)
            if matched:
                st.session_state["input_lat"] = float(matched["lat"])
                st.session_state["input_lon"] = float(matched["lon"])
                st.session_state["input_depth"] = float(matched["depth"])
                st.session_state["last_applied_click"] = None
                # Simpan caption BMKG untuk ditampilkan
                tgl = matched.get("tanggal_utc", "")
                eid = matched.get("event_id", "")
                if tgl or eid:
                    st.session_state["preset_caption"] = f"Sumber: katalog BMKG · {tgl} UTC · {eid}"
                else:
                    st.session_state["preset_caption"] = ""
        else:
            st.session_state["preset_caption"] = ""

    def on_city_change():
        sel = st.session_state.get("city_selector")
        if sel and sel != "-- Pilih Kota Acuan Seismik --":
            matched_c = next((c for c in INDONESIA_CITIES if c["name"] == sel), None)
            if matched_c:
                st.session_state["input_lat"] = float(matched_c["lat"])
                st.session_state["input_lon"] = float(matched_c["lon"])
                st.session_state["input_depth"] = float(matched_c["depth"])
                st.session_state["last_applied_click"] = None
                st.session_state["preset_caption"] = ""

    with col_inp:
        st.subheader("Parameter Lokasi & Hiposenter")
        
        # Selectbox Preset Gempa Historis
        preset_names = [p["label"] for p in HISTORICAL_PRESETS]
        st.selectbox(
            "Pilih Preset Gempa Historis BMKG:",
            options=preset_names,
            key="preset_selector",
            on_change=on_preset_change,
            help="Gempa yang tercatat di katalog BMKG 1998–2024 (data model)"
        )
        # Caption sumber BMKG (muncul jika preset dipilih dari katalog)
        if st.session_state.get("preset_caption"):
            st.caption(st.session_state["preset_caption"])

        # Selectbox Kota Acuan
        city_names = ["-- Pilih Kota Acuan Seismik --"] + [c["name"] for c in INDONESIA_CITIES]
        st.selectbox(
            "Cari Koordinat Kota Acuan:",
            options=city_names,
            key="city_selector",
            on_change=on_city_change
        )

        st.markdown("---")
        
        # Form Input Koordinat (TANPA argumen value, murni terikat key)
        c_lat, c_lon = st.columns(2)
        with c_lat:
            val_lat = st.number_input(
                "Lintang / Latitude (°)",
                min_value=float(su.LAT_RANGE[0]),
                max_value=float(su.LAT_RANGE[1]),
                step=0.05,
                format="%.3f",
                key="input_lat",
                help="Rentang: −15.0 s.d. 8.0"
            )
        with c_lon:
            val_lon = st.number_input(
                "Bujur / Longitude (°)",
                min_value=float(su.LON_RANGE[0]),
                max_value=float(su.LON_RANGE[1]),
                step=0.05,
                format="%.3f",
                key="input_lon",
                help="Rentang: 94.0 s.d. 142.0"
            )
            
        val_depth = st.slider(
            "Kedalaman Hiposenter / Depth (km)",
            min_value=float(su.DEPTH_RANGE[0]),
            max_value=float(su.DEPTH_RANGE[1]),
            step=1.0,
            key="input_depth",
            help="Rentang: 0 s.d. 700 km"
        )
        
        # Indikator Kedalaman Fisis
        if val_depth < 70.0:
            d_desc = "Kerak Dangkal (<70 km) — Sering dirasakan kuat di permukaan"
        elif val_depth <= 300.0:
            d_desc = "Menengah (70–300 km) — Zona penunjaman subduksi lempeng"
        else:
            d_desc = "Dalam (>300 km) — Zona Wadati-Benioff mantel bumi"
        st.caption(d_desc)
        
        # Kontrol Zoom Peta
        if "map_zoom_lock" not in st.session_state:
            st.session_state["map_zoom_lock"] = True
            
        col_m1, col_m2 = st.columns([7, 3])
        with col_m1:
            st.caption("Klik peta di bawah untuk memilih lokasi langsung:")
        with col_m2:
            if st.session_state["map_zoom_lock"]:
                if st.button("Zoom Peta", help="Buka kunci scroll roda mouse"):
                    st.session_state["map_zoom_lock"] = False
                    st.rerun()
            else:
                if st.button("Kunci Zoom", help="Kunci roda mouse agar halaman dapat di-scroll"):
                    st.session_state["map_zoom_lock"] = True
                    st.rerun()

        # Render Peta Folium
        m = folium.Map(
            location=[val_lat, val_lon],
            zoom_start=6,
            tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            attr="&copy; OpenStreetMap contributors",
            scrollWheelZoom=not st.session_state["map_zoom_lock"]
        )
        
        # Radius Spasial 50 km & 150 km
        folium.Circle(
            location=[val_lat, val_lon],
            radius=50000,
            color="#3B82F6",
            weight=1.5,
            fill=True,
            fill_color="#93C5FD",
            fill_opacity=0.15,
            tooltip="Radius Spasial 50 km dari Episenter"
        ).add_to(m)
        
        folium.Circle(
            location=[val_lat, val_lon],
            radius=150000,
            color="#64748B",
            weight=1.2,
            fill=True,
            fill_color="#CBD5E1",
            fill_opacity=0.10,
            tooltip="Radius Spasial 150 km dari Episenter"
        ).add_to(m)
        
        # Marker Input
        folium.Marker(
            location=[val_lat, val_lon],
            popup=f"<b>Titik Uji Seismik</b><br>Lat: {val_lat:.3f}°<br>Lon: {val_lon:.3f}°<br>Depth: {val_depth:.1f} km",
            tooltip="Titik Episenter yang Dianalisis",
            icon=folium.Icon(color="red", icon="crosshairs", prefix="fa")
        ).add_to(m)
        
        map_out = st_folium(m, height=270, use_container_width=True, key="sim_map")
        if map_out and map_out.get("last_clicked"):
            c_lat = round(float(map_out["last_clicked"]["lat"]), 3)
            c_lon = round(float(map_out["last_clicked"]["lng"]), 3)
            click_coord = (c_lat, c_lon)
            if su.LAT_RANGE[0] <= c_lat <= su.LAT_RANGE[1] and su.LON_RANGE[0] <= c_lon <= su.LON_RANGE[1]:
                if click_coord != st.session_state.get("last_applied_click") and (abs(c_lat - val_lat) > 0.001 or abs(c_lon - val_lon) > 0.001):
                    st.session_state["pending_click"] = click_coord
                    st.rerun()
                    
        btn_run = st.button("Jalankan Analisis Seismik", type="primary", use_container_width=True)

    # Jalankan prediksi dan simpan ke MongoDB HANYA saat tombol submit ditekan secara eksplisit
    if btn_run:
        input_errors = su.validate_input(val_lat, val_lon, val_depth)
        if input_errors:
            st.session_state["sim_errors"] = input_errors
            st.session_state.pop("sim_result", None)
        else:
            st.session_state.pop("sim_errors", None)
            # Prediksi Resmi via su.predict (SATU-SATUNYA SUMBER KEBENARAN)
            res_df = su.predict(art, [val_lat], [val_lon], [val_depth])
            res_row = res_df.iloc[0]
            near_city, near_dist = find_nearest_city(val_lat, val_lon)

            exec_seq = st.session_state.get("sim_exec_counter", 0) + 1
            st.session_state["sim_exec_counter"] = exec_seq
            exec_id = f"{datetime.now(timezone.utc).isoformat()}#{exec_seq}"

            st.session_state["sim_result"] = {
                "exec_id": exec_id,
                "lat": float(val_lat),
                "lon": float(val_lon),
                "depth": float(val_depth),
                "res": res_row.to_dict(),
                "near_city": near_city,
                "near_dist": near_dist
            }

            # Proteksi anti-duplikat: pastikan insert MongoDB hanya 1x per ID eksekusi tombol
            if st.session_state.get("last_saved_exec_id") != exec_id:
                wib_now = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S WIB")
                record_mongo = {
                    "waktu_wib": wib_now,
                    "latitude": float(val_lat),
                    "longitude": float(val_lon),
                    "depth_km": float(val_depth),
                    "zona": str(res_row["zona"]),
                    "kategori_prediksi": str(res_row["kategori_prediksi"]),
                    "p_m5": float(res_row["P(M≥5,0)"]),
                    "kota_terdekat": f"{near_city} ({near_dist} km)"
                }
                save_simulation(record_mongo)
                st.session_state["last_saved_exec_id"] = exec_id

    with col_res:
        st.subheader("Hasil Analisis Model")

        sim_errors = st.session_state.get("sim_errors")
        sim_result = st.session_state.get("sim_result")

        if sim_errors:
            for err in sim_errors:
                st.error(err)
        elif sim_result is not None:
            res = sim_result["res"]
            near_city = sim_result["near_city"]
            near_dist = sim_result["near_dist"]

            # Tandai jika input diubah sejak analisis terakhir dijalankan
            if (
                abs(float(val_lat) - sim_result["lat"]) > 1e-6
                or abs(float(val_lon) - sim_result["lon"]) > 1e-6
                or abs(float(val_depth) - sim_result["depth"]) > 1e-6
            ):
                st.caption("Parameter input berubah. Tekan **Jalankan Analisis Seismik** untuk memperbarui hasil & menyimpannya ke riwayat.")

            # Peringatan Ekstrapolasi jika data sel historis minim
            if res["peringatan"]:
                st.warning(f"{res['peringatan']} (Kejadian historis di sel grid ini: {res['kejadian_historis_sel']})")

            # Kartu Indikator Utama (Teks lengkap tanpa terpotong)
            c_k1, c_k2, c_k3 = st.columns(3)
            with c_k1:
                st.metric("Zona Seismik", res["zona"])
            with c_k2:
                st.metric("Kategori Paling Umum", res["kategori_prediksi"])
            with c_k3:
                st.metric("Peluang M ≥ 5,0", f"{res['P(M≥5,0)']:.1%}")

            st.caption(f"Kota terdekat: **{near_city}** (±{near_dist} km)")

            # Grafik Batang Peluang 4 Kategori Magnitudo (Urutan su.MAG_LABELS eksplisit via Altair)
            st.markdown("**Distribusi Peluang Kategori Magnitudo:**")
            proba_rows = [{"Kategori": label, "Peluang": float(res[f"P({label})"])} for label in su.MAG_LABELS]
            chart_df = pd.DataFrame(proba_rows)
            chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#0F172A")
                .encode(
                    x=alt.X("Kategori:N", sort=su.MAG_LABELS, title="Kategori Magnitudo", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Peluang:Q", title="Peluang", axis=alt.Axis(format="%")),
                    tooltip=[alt.Tooltip("Kategori:N"), alt.Tooltip("Peluang:Q", format=".2%")]
                )
                .properties(height=260)
            )
            st.altair_chart(chart, use_container_width=True)

            # Profil Zona Terkait
            z_id = int(res["zone_id"])
            if z_id != -1 and not profile_df.empty:
                z_prof = profile_df[profile_df["zone_id"] == z_id]
                if not z_prof.empty:
                    st.markdown(f"**Ringkasan Karakteristik {res['zona']}:**")
                    zp = z_prof.iloc[0]
                    c_zp1, c_zp2, c_zp3 = st.columns(3)
                    c_zp1.markdown(f"• **Jumlah Kejadian:** {zp['jumlah']:,} gempa")
                    c_zp2.markdown(f"• **Kedalaman Median:** {zp['kedalaman_median']:.1f} km")
                    c_zp3.markdown(f"• **Frekuensi M≥5:** {zp['M5_per_tahun']:.1f} kejadian/thn")

            # Kartu Kesimpulan & Panduan untuk Masyarakat Awam (reaktif terhadap hasil aktif)
            guidance = build_public_guidance(
                lat=sim_result["lat"],
                lon=sim_result["lon"],
                depth_km=sim_result["depth"],
                kategori_prediksi=res["kategori_prediksi"],
                near_city=near_city,
                near_dist=near_dist,
                zona=str(res["zona"]),
                p_m5=float(res["P(M≥5,0)"]),
            )
            render_public_guidance_card(guidance)
        else:
            st.info(
                "Pilih lokasi pada form input, preset BMKG, kota acuan, atau klik langsung pada peta, "
                "lalu tekan tombol **Jalankan Analisis Seismik** untuk menjalankan simulasi model dan mencatatnya ke riwayat."
            )

    # Riwayat Simulasi Terbaru
    st.divider()
    st.subheader("Riwayat Simulasi Terbaru")
    hist_records, is_db_connected = get_recent_history(limit=8)
    if is_db_connected and hist_records:
        df_hist = pd.DataFrame(hist_records)
        st.dataframe(df_hist, use_container_width=True, hide_index=True)
    elif not is_db_connected:
        st.info("Koneksi riwayat database daring (MongoDB) belum dikonfigurasi pada secrets; riwayat sesi disimpan lokal di memori.")

# =============================================================
# TAB 2 — ANALISIS BATCH CSV
# =============================================================
BATCH_COLUMN_ALIASES = {
    "latitude": ["latitude", "lat", "lintang", "lintang_deg", "y"],
    "longitude": ["longitude", "lon", "long", "lng", "bujur", "bujur_deg", "x"],
    "depth_km": ["depth_km", "depth", "depthkm", "kedalaman", "kedalaman_km", "dalam", "z"],
}

BATCH_LOCATION_ALIASES = ("lokasi", "wilayah", "kota", "city")
BATCH_TIME_ALIASES = ("waktu", "time")
BATCH_MAIN_COLUMNS = [
    "lokasi",
    "latitude",
    "longitude",
    "depth_km",
    "zone_id",
    "zona",
    "kategori_prediksi",
    *[f"P({lbl})" for lbl in su.MAG_LABELS],
]

COMPASS_ID_MAP = {
    "N": "Utara",
    "S": "Selatan",
    "E": "Timur",
    "W": "Barat",
    "NE": "Timur Laut",
    "NW": "Barat Laut",
    "SE": "Tenggara",
    "SW": "Barat Daya",
    "NNE": "Timur Laut",
    "ENE": "Timur Laut",
    "NNW": "Barat Laut",
    "WNW": "Barat Laut",
    "SSE": "Tenggara",
    "ESE": "Tenggara",
    "SSW": "Barat Daya",
    "WSW": "Barat Daya",
}
_USGS_DIR_OF_RE = re.compile(
    r"(?i)\b(NNE|ENE|NNW|WNW|SSE|ESE|SSW|WSW|NE|NW|SE|SW|N|S|E|W)\s+of\b"
)


def translate_usgs_place(place_val, lat: float, lon: float) -> str:
    """Terjemahkan format lokasi USGS (mis. '142 km SSW of ...') ke Bahasa Indonesia."""
    if pd.isna(place_val) or str(place_val).strip() == "":
        city, dist = find_nearest_city(lat, lon)
        return f"{city} ({dist} km)"
    text = str(place_val).strip()
    return _USGS_DIR_OF_RE.sub(
        lambda m: f"{COMPASS_ID_MAP[m.group(1).upper()]} dari",
        text,
    )


def format_batch_outputs(valid_df: pd.DataFrame, res_pred: pd.DataFrame, extra_cols: list):
    """Susun tabel web (template baku 11 kolom + opsional waktu) dan tabel unduhan CSV."""
    lats = valid_df["latitude"].to_numpy(dtype=float)
    lons = valid_df["longitude"].to_numpy(dtype=float)

    loc_src = next((c for c in BATCH_LOCATION_ALIASES if c in extra_cols), None)
    lokasi_vals = []
    if loc_src is not None:
        for val, la, lo in zip(valid_df[loc_src], lats, lons):
            if pd.isna(val) or str(val).strip() == "":
                city, dist = find_nearest_city(la, lo)
                lokasi_vals.append(f"{city} ({dist} km)")
            else:
                lokasi_vals.append(str(val).strip())
    elif "place" in extra_cols:
        for val, la, lo in zip(valid_df["place"], lats, lons):
            lokasi_vals.append(translate_usgs_place(val, la, lo))
    else:
        for la, lo in zip(lats, lons):
            city, dist = find_nearest_city(la, lo)
            lokasi_vals.append(f"{city} ({dist} km)")

    base_df = res_pred.reset_index(drop=True).copy()
    base_df["lokasi"] = lokasi_vals

    # Susun DataFrame pratinjau web sesuai template baku 11 kolom (+ opsional 'waktu' setelah 'lokasi')
    time_src = next((c for c in BATCH_TIME_ALIASES if c in extra_cols), None)
    web_cols = list(BATCH_MAIN_COLUMNS)
    if time_src is not None:
        base_df["waktu"] = valid_df[time_src].reset_index(drop=True)
        web_cols = ["lokasi", "waktu", *BATCH_MAIN_COLUMNS[1:]]
    web_df = base_df[web_cols].copy()

    # Susun DataFrame unduhan CSV: 11 kolom baku di depan, lalu kolom tambahan bawaan asli
    trailing_orig_cols = [c for c in extra_cols if c != loc_src]
    download_df = base_df[BATCH_MAIN_COLUMNS].copy()
    for col in trailing_orig_cols:
        if col not in download_df.columns:
            download_df[col] = valid_df[col].reset_index(drop=True)
    for meta_col in ("P(M≥5,0)", "kejadian_historis_sel", "peringatan"):
        if meta_col in base_df.columns and meta_col not in download_df.columns:
            download_df[meta_col] = base_df[meta_col]

    return web_df, download_df


def read_uploaded_csv_auto(uploaded_file) -> pd.DataFrame:
    """Baca berkas CSV dengan deteksi delimiter otomatis (koma/titik koma) dan aman encoding."""
    for enc in ("utf-8-sig", "latin1"):
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file, sep=None, engine="python")


def _to_numeric_clean(series: pd.Series) -> pd.Series:
    """Konversi series ke numerik (mendukung koma desimal Indonesia) dan ubah gagal -> NaN."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.strip().str.replace(",", ".", regex=False)
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "none": np.nan, "null": np.nan, "na": np.nan, "NaN": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def prepare_batch_dataframe(df_raw: pd.DataFrame):
    """Normalisasi nama kolom sinonim, bersihkan NaN, dan saring domain Indonesia.

    Return dict:
      - missing_groups: list nama kelompok kolom wajib yang tidak ditemukan
      - valid_df: DataFrame baris valid (memuat latitude, longitude, depth_km + kolom ekstra)
      - extra_cols: daftar nama kolom tambahan yang dipertahankan
      - dropped_nan: jumlah baris dibuang akibat NaN/non-numerik
      - out_of_domain: jumlah baris dilewati karena di luar domain Indonesia
    """
    norm_names = [str(c).lstrip("\ufeff").strip().lower() for c in df_raw.columns]
    dedup_cols = []
    seen = set()
    keep_idx = []
    for idx, name in enumerate(norm_names):
        if name not in seen:
            seen.add(name)
            dedup_cols.append(name)
            keep_idx.append(idx)

    df_norm = df_raw.iloc[:, keep_idx].copy()
    df_norm.columns = dedup_cols

    mapped_sources = {}
    missing_groups = []
    for target_col, aliases in BATCH_COLUMN_ALIASES.items():
        found = next((a for a in aliases if a in df_norm.columns), None)
        if found is None:
            missing_groups.append(target_col)
        else:
            mapped_sources[target_col] = found

    if missing_groups:
        return {
            "missing_groups": missing_groups,
            "valid_df": pd.DataFrame(),
            "extra_cols": [],
            "dropped_nan": 0,
            "out_of_domain": 0,
        }

    selected_src_set = set(mapped_sources.values())
    extra_cols = [c for c in df_norm.columns if c not in selected_src_set]

    work_df = pd.DataFrame(index=df_norm.index)
    for target_col in su.REQUIRED_COLUMNS:
        work_df[target_col] = _to_numeric_clean(df_norm[mapped_sources[target_col]])
    for col in extra_cols:
        work_df[col] = df_norm[col]

    n_before_nan = len(work_df)
    work_df = work_df.dropna(subset=su.REQUIRED_COLUMNS).reset_index(drop=True)
    dropped_nan = n_before_nan - len(work_df)

    mask_domain = (
        work_df["latitude"].between(su.LAT_RANGE[0], su.LAT_RANGE[1])
        & work_df["longitude"].between(su.LON_RANGE[0], su.LON_RANGE[1])
        & work_df["depth_km"].between(su.DEPTH_RANGE[0], su.DEPTH_RANGE[1])
    )
    valid_df = work_df[mask_domain].reset_index(drop=True)
    out_of_domain = int((~mask_domain).sum())

    return {
        "missing_groups": [],
        "valid_df": valid_df,
        "extra_cols": extra_cols,
        "dropped_nan": dropped_nan,
        "out_of_domain": out_of_domain,
    }


with tab2:
    st.subheader("Analisis Berkas CSV (Batch Processing)")
    st.markdown(
        "Unggah file CSV (pemisah `,` atau `;`) yang memuat kolom lokasi & kedalaman "
        "(mendukung format katalog **BMKG**, **USGS**, maupun **Excel lokal** dalam Bahasa Indonesia/Inggris). "
        "Titik di luar batas wilayah Indonesia akan disaring otomatis."
    )
    
    st.download_button(
        "Unduh Format Contoh CSV",
        data=su.example_csv(),
        file_name="contoh_input_seismik.csv",
        mime="text/csv",
        help="Gunakan berkas template CSV ini untuk memastikan nama kolom sesuai."
    )
    
    uploaded_file = st.file_uploader("Pilih Berkas CSV:", type=["csv"])
    if uploaded_file is None:
        st.session_state.pop("batch_file_sig", None)
        st.session_state.pop("batch_result_data", None)
    else:
        file_sig = f"{getattr(uploaded_file, 'name', '')}:{getattr(uploaded_file, 'size', 0)}"
        if st.session_state.get("batch_file_sig") != file_sig:
            st.session_state["batch_file_sig"] = file_sig
            st.session_state.pop("batch_result_data", None)

        try:
            df_upload = read_uploaded_csv_auto(uploaded_file)
        except Exception as ex:
            st.error(f"Gagal membaca file CSV: {ex}")
            df_upload = None
            
        if df_upload is not None:
            prep = prepare_batch_dataframe(df_upload)
            missing_groups = prep["missing_groups"]

            if missing_groups:
                alias_hints = ", ".join(
                    f"`{g}` ({'/'.join(BATCH_COLUMN_ALIASES[g][:4])}/...)" for g in missing_groups
                )
                st.error(
                    f"Kelompok kolom wajib berikut tidak ditemukan pada berkas CSV: {alias_hints}."
                )
            elif len(prep["valid_df"]) == 0:
                st.error(
                    f"Tidak ada baris data valid di dalam batas wilayah Indonesia "
                    f"(Lintang {su.LAT_RANGE[0]:g} s.d. {su.LAT_RANGE[1]:g}, "
                    f"Bujur {su.LON_RANGE[0]:g} s.d. {su.LON_RANGE[1]:g}, "
                    f"Kedalaman {su.DEPTH_RANGE[0]:g} s.d. {su.DEPTH_RANGE[1]:g} km) untuk diproses."
                )
            else:
                valid_df = prep["valid_df"]
                extra_cols = prep["extra_cols"]
                out_of_domain = prep["out_of_domain"]
                dropped_nan = prep["dropped_nan"]

                # Validasi konsistensi lewat seismic_utils sebelum prediksi
                checked_df, _ = su.validate_frame(valid_df[su.REQUIRED_COLUMNS])
                ok_mask = checked_df["valid"].to_numpy()
                valid_df = valid_df.loc[ok_mask].reset_index(drop=True)

                if out_of_domain > 0:
                    st.info(
                        f"Terdeteksi **{len(valid_df)}** baris valid di wilayah Indonesia "
                        f"(**{out_of_domain}** baris di luar batas domain Indonesia otomatis dilewati)."
                    )
                else:
                    st.info(f"Berkas siap dianalisis: **{len(valid_df)}** baris valid di wilayah Indonesia.")

                if dropped_nan > 0:
                    st.caption(f"{dropped_nan} baris dengan nilai koordinat/kedalaman kosong atau non-numerik telah dibersihkan.")

                # Tombol konfirmasi eksplisit agar tidak auto-analisis saat upload
                btn_batch = st.button(
                    "Jalankan Analisis Batch CSV",
                    type="primary",
                    use_container_width=True,
                    key="btn_batch_analyze"
                )

                if btn_batch:
                    with st.spinner(f"Memproses {len(valid_df)} baris data valid..."):
                        res_pred = su.predict(art, valid_df["latitude"], valid_df["longitude"], valid_df["depth_km"])
                        web_df, download_df = format_batch_outputs(valid_df, res_pred, extra_cols)

                    st.session_state["batch_result_data"] = {
                        "web_df": web_df,
                        "download_df": download_df,
                    }

                saved_data = st.session_state.get("batch_result_data")
                if saved_data is not None:
                    web_df = saved_data["web_df"]
                    download_df = saved_data["download_df"]
                    st.success(f"Berhasil memproses **{len(web_df)} baris** data valid.")
                    st.dataframe(web_df, use_container_width=True, hide_index=True)

                    # Tombol Unduh Hasil (11 kolom baku di depan + kolom asli pengguna di belakang)
                    csv_bytes = download_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Unduh Hasil Prediksi CSV",
                        data=csv_bytes,
                        file_name="hasil_prediksi_seismik.csv",
                        mime="text/csv"
                    )

                    # Grafik Ringkasan Distribusi
                    st.markdown("---")
                    st.subheader("Distribusi Hasil Batch")
                    c_b1, c_b2 = st.columns(2)
                    with c_b1:
                        st.markdown("**Frekuensi per Zona Seismik:**")
                        zone_counts = web_df["zona"].value_counts()
                        st.bar_chart(zone_counts)
                    with c_b2:
                        st.markdown("**Frekuensi per Kategori Magnitudo:**")
                        cat_counts = web_df["kategori_prediksi"].value_counts()
                        st.bar_chart(cat_counts)

# =============================================================
# TAB 3 — PROFIL ZONA SEISMIK
# =============================================================
with tab3:
    st.subheader("Profil Karakteristik 7 Zona Seismik Indonesia")
    st.caption("Pusat klaster ditentukan menggunakan algoritma K-Means spasial 3D proyeksi kartesius km.")
    
    # Tabel Profil Lengkap
    if not profile_df.empty:
        disp_profile = profile_df.copy()
        rename_map = {
            "nama_zona": "Nama Zona",
            "jumlah": "Total Gempa",
            "kedalaman_median": "Kedalaman Median (km)",
            "mag_rata2": "Magnitudo Rata-rata",
            "mag_maks": "Magnitudo Maks",
            "n_M5": "Jumlah M≥5",
            "M5_per_tahun": "Rata-rata M≥5/Tahun",
            "persen": "Proporsi (%)",
            "cakupan_lintang": "Rentang Lintang",
            "cakupan_bujur": "Rentang Bujur"
        }
        cols_to_show = [c for c in rename_map.keys() if c in disp_profile.columns]
        st.dataframe(
            disp_profile[cols_to_show].rename(columns=rename_map),
            use_container_width=True,
            hide_index=True
        )
    
    # Grafik Frekuensi Gempa Merusak (M5_per_tahun)
    if "M5_per_tahun" in profile_df.columns:
        st.markdown("**Perbandingan Aktivitas Gempa Merusak ($M \\ge 5.0$) per Tahun:**")
        chart_m5 = profile_df[["nama_zona", "M5_per_tahun"]].set_index("nama_zona")
        st.bar_chart(chart_m5)
        
    # Peta Sebaran 6.000 Titik Sampel
    st.markdown("**Sebaran Sampel Spasial per Zona Seismik (6.000 Titik Representatif):**")
    st.map(map_pts, latitude="latitude", longitude="longitude", color="color", size=1800)
    
    st.info(
        "**Keterangan:** Nama zona merupakan label representatif dari pusat spasial zona (*centroid*). "
        "Batas fisiografis aktual ditentukan oleh rentang koordinat cakupan lintang, bujur, dan geometri penunjaman lempeng."
    )

# =============================================================
# TAB 4 — PERFORMA MODEL (SEMUA ANGKA DARI BUNDLE)
# =============================================================
with tab4:
    st.subheader("Evaluasi & Validasi Ilmiah Model")
    st.caption(
        "Seluruh metrik dan tabel performa diekstrak langsung dari artefak riset "
        "untuk menjamin integritas data (tanpa angka hard-code)."
    )
    
    # Metrik Utama
    m_clust = art["metrics"]["clustering"]
    m_class = art["metrics"]["classification"]
    
    st.markdown("#### 1. Metrik Kinerja Utama")
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Silhouette Score (Test)", f"{m_clust['silhouette']:.4f}")
    col_m2.metric("Stabilitas ARI (Replikasi)", f"{m_clust['ari_mean']:.4f}")
    col_m3.metric("Macro-F1 (Klasifikasi)", f"{m_class['Macro-F1']:.4f}")
    col_m4.metric("Recall M ≥ 5,0", f"{m_class['Recall M≥5']:.4f}")
    
    col_m5, col_m6, col_m7, col_m8 = st.columns(4)
    col_m5.metric("Davies-Bouldin Index", f"{m_clust['dbi']:.4f}")
    col_m6.metric("Calinski-Harabasz", f"{m_clust['ch']:.1f}")
    col_m7.metric("Balanced Accuracy", f"{m_class['Balanced acc.']:.4f}")
    col_m8.metric("ROC-AUC OvR Macro", f"{m_class['ROC-AUC (OvR macro)']:.4f}")
    
    st.caption(
        "**Catatan Metodologi:** Akurasi mentah (~80%) bukan acuan utama karena data didominasi oleh "
        "gempa kecil (<4,0). Fokus utama adalah Macro-F1 dan Recall M≥5 untuk mendeteksi potensi bahaya gempa besar."
    )
    
    st.divider()
    
    # Tabel Perbandingan 5 Algoritma Clustering
    rep = art.get("report_tables", {})
    if "perbandingan_clustering" in rep:
        st.markdown("#### 2. Perbandingan 5 Algoritma Klasterisasi Spasial 3D")
        st.caption("Syarat wajib eliminasi: Noise ≤ 25% dan Stabilitas ARI ≥ 0.80.")
        st.dataframe(pd.DataFrame(rep["perbandingan_clustering"]), use_container_width=True, hide_index=True)
        
    # Kriteria Keberhasilan
    if "kriteria_keberhasilan" in rep:
        st.markdown("#### 3. Kriteria Keberhasilan Riset")
        st.dataframe(pd.DataFrame(rep["kriteria_keberhasilan"]), use_container_width=True, hide_index=True)
        
    # Perbandingan Klasifikasi
    if "perbandingan_klasifikasi" in rep:
        st.markdown("#### 4. Perbandingan Model Klasifikasi (Random Forest vs Baseline)")
        st.dataframe(pd.DataFrame(rep["perbandingan_klasifikasi"]), use_container_width=True, hide_index=True)
        
    # Confusion Matrix
    if "confusion_matrix" in rep:
        st.markdown("#### 5. Confusion Matrix Klasifikasi")
        cm_dict = rep["confusion_matrix"]
        cm_labels = cm_dict["labels"]
        cm_mat = np.array(cm_dict["matrix"])
        cm_df = pd.DataFrame(cm_mat, index=[f"Aktual: {l}" for l in cm_labels], columns=[f"Prediksi: {l}" for l in cm_labels])
        st.dataframe(cm_df, use_container_width=True)
        
    # Feature Importance
    if "feature_importance" in rep:
        st.markdown("#### 6. Tingkat Pengaruh Fitur (Feature Importance)")
        st.caption("Fitur murni fisis spasial & kedalaman tanpa kebocoran waktu atau target magnitudo.")
        fi_df = pd.DataFrame(rep["feature_importance"])
        sort_cols = [c for c in ["Impurity (MDI)", "Permutation (Δ macro-F1)"] if c in fi_df.columns]
        if sort_cols:
            fi_df = fi_df.sort_values(by=sort_cols[0], ascending=False).reset_index(drop=True)
        st.dataframe(fi_df, use_container_width=True, hide_index=True)
        
    # Uji Temporal & Ablasi
    c_ut, c_ab = st.columns(2)
    with c_ut:
        if "uji_temporal" in rep:
            st.markdown("#### 7. Uji Stabilitas Temporal")
            st.dataframe(pd.DataFrame(rep["uji_temporal"]), use_container_width=True, hide_index=True)
    with c_ab:
        if "ablasi_fitur_zona" in rep:
            st.markdown("#### 8. Uji Ablasi Fitur Zona Seismik")
            st.dataframe(pd.DataFrame(rep["ablasi_fitur_zona"]), use_container_width=True, hide_index=True)

# =============================================================
# TAB 5 — PANDUAN & KAMUS DATA
# =============================================================
with tab5:
    st.subheader("Panduan Penggunaan & Dokumentasi Metodologi")
    
    st.markdown("""
    ### Cara Menggunakan Aplikasi
    1. **Pilih Lokasi:** Tentukan titik koordinat dengan mengetik lintang & bujur, memilih preset kota acuan, atau mengklik langsung pada peta interaktif.
    2. **Atur Kedalaman:** Geser slider kedalaman hiposenter gempa (0 s.d. 700 km).
    3. **Jalankan Analisis:** Klik tombol **Jalankan Analisis Seismik** untuk memperoleh estimasi zona dan peluang magnitudo.
    4. **Analisis Berkas:** Buka tab **Analisis Batch CSV** untuk mengunggah ratusan titik koordinat sekaligus.
    
    ---
    
    ### Kamus Variabel Input & Rentang yang Didukung
    | Parameter | Satuan | Rentang Valid | Keterangan Fisis |
    |---|---|---|---|
    | **Latitude (Lintang)** | Derajat desimal (°) | −15.0 s.d. 8.0 | Koordinat lintang wilayah kepulauan Indonesia |
    | **Longitude (Bujur)** | Derajat desimal (°) | 94.0 s.d. 142.0 | Koordinat bujur wilayah kepulauan Indonesia |
    | **Depth (Kedalaman)** | Kilometer (km) | 0.0 s.d. 700.0 | Kedalaman pusat pelepasan energi gempa (hiposenter) |
    
    ---
    
    ### 4 Kategori Magnitudo Gempa (Model Baru Bebas Leakage)
    1. **Kecil (< 4,0):** Getaran mikro hingga minor; umumnya hanya terdeteksi seismometer sensitif.
    2. **Ringan (4,0 – 4,9):** Getaran terasa di dalam ruangan; minim risiko kerusakan struktural.
    3. **Sedang (5,0 – 5,9):** Gempa kuat tingkat menengah; berpotensi menimbulkan kerusakan ringan pada konstruksi rapuh.
    4. **Kuat (≥ 6,0):** Gempa merusak signifikan; dapat memicu deformasi tektonik besar atau bahaya sekunder.
    
    ---
    
    ### Ringkasan Siklus CRISP-DM & Bebas Data Leakage
    Aplikasi ini mengintegrasikan seluruh tahapan standar CRISP-DM:
    * **Spasial Kartesius 3D:** Koordinat bola bumi diproyeksikan secara equirectangular ke satuan kilometer datar dengan titik acuan tengah Indonesia ($-2.5^\\circ$ LU, $118.0^\\circ$ BT) agar jarak antarkoordinat berdimensi Euclidean yang sebanding dengan kedalaman.
    * **Klasterisasi 7 Zona Seismik:** Memanfaatkan model **K-Means (k=7)** yang terpilih dari perbandingan 5 algoritma (DBSCAN, HDBSCAN, GMM, Agglomerative) karena stabilitas replikasi ARI tertinggi (0.988) dan noise 0%.
    * **Klasifikasi Anti-Leakage:** Seluruh fitur waktu (Tahun, Jam, Bulan) dan fitur magnitudo sengaja **dieliminasi dari variabel input**. Model murni memprediksi kecenderungan magnitudo berdasarkan karakteristik spasial hiposenter, jarak ke sentroid zona, dan densitas historis sel grid.
    
    ---
    
    ### Keterbatasan Model & Hak Cipta Data
    * **Bukan Alat Peramal Waktu:** Model AI ini tidak dapat dan tidak ditujukan untuk memprediksi tanggal atau jam terjadinya gempa bumi di masa depan.
    * **Katalog BMKG:** Data historis bersumber dari Katalog Gempabumi BMKG periode 1998–2024 dengan lisensi *Creative Commons Attribution 4.0 International (CC BY 4.0)*.
    """)
