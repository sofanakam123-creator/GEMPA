# Preset gempa historis — SEMUA diambil dari katalog BMKG 1998–2024 (data proyek).
# Koordinat, kedalaman, magnitudo, dan tanggal sesuai entri katalog (lihat event_id).
# Aturan: gempa merusak/terkenal yang tercatat di katalog; zona tanpa gempa terkenal diwakili
# gempa terbesar yang tercatat di zona itu. Hanya lat/lon/depth yang dipakai sebagai input model.
HISTORICAL_PRESETS = [
    {"label": "Pilih Preset Gempa Historis...", "lat": -8.30, "lon": 116.40, "depth": 10.0},
    {"label": "Gempa Simeulue 2010 · M7,7 · Z1 · Sumatra", "lat": 2.24, "lon": 97.11, "depth": 29.0, "tanggal_utc": "6 Apr 2010", "event_id": "BMKG-20100406221503-001"},
    {"label": "Gempa Padang 2009 · M7,7 · Z1 · Sumatra", "lat": -0.8, "lon": 99.88, "depth": 81.0, "tanggal_utc": "30 Sep 2009", "event_id": "BMKG-20090930101610-001"},
    {"label": "Gempa Mentawai 2010 · M7,1 · Z1 · Sumatra", "lat": -3.49, "lon": 100.14, "depth": 19.0, "tanggal_utc": "25 Okt 2010", "event_id": "BMKG-20101025144221-001"},
    {"label": "Gempa Pasaman Barat 2022 · M6,2 · Z1 · Sumatra", "lat": 0.17, "lon": 99.95, "depth": 10.0, "tanggal_utc": "25 Feb 2022", "event_id": "BMKG-20220225013929-001"},
    {"label": "Gempa Banten 2022 · M6,5 · Z2 · Jawa", "lat": -6.84, "lon": 105.3, "depth": 58.0, "tanggal_utc": "14 Jan 2022", "event_id": "BMKG-20220114090544-001"},
    {"label": "Gempa dalam Laut Jawa 2020 · M6,1 · Z2 · Jawa", "lat": -5.69, "lon": 110.63, "depth": 536.0, "tanggal_utc": "6 Jul 2020", "event_id": "BMKG-20200706225447-001"},
    {"label": "Gempa Cianjur 2022 · M5,6 · Z2 · Jawa", "lat": -6.87, "lon": 107.02, "depth": 11.0, "tanggal_utc": "21 Nov 2022", "event_id": "BMKG-20221121062111-001"},
    {"label": "Gempa terbesar tercatat 2009 · M7,0 · Z3 · Bali–Nusa Tenggara", "lat": -8.92, "lon": 117.97, "depth": 244.0, "tanggal_utc": "15 Jul 2009", "event_id": "BMKG-20090715095806-001"},
    {"label": "Gempa terbesar tercatat 2020 · M7,3 · Z4 · Sulawesi", "lat": -5.19, "lon": 122.83, "depth": 374.0, "tanggal_utc": "21 Agu 2020", "event_id": "BMKG-20200821041202-001"},
    {"label": "Gempa Talaud 2009 · M7,2 · Z5 · Laut Maluku–Halmahera", "lat": 3.85, "lon": 126.69, "depth": 64.0, "tanggal_utc": "11 Feb 2009", "event_id": "BMKG-20090211173457-001"},
    {"label": "Gempa Halmahera Selatan 2019 · M7,1 · Z5 · Laut Maluku–Halmahera", "lat": -0.54, "lon": 128.1, "depth": 17.0, "tanggal_utc": "14 Jul 2019", "event_id": "BMKG-20190714091051-001"},
    {"label": "Gempa Laut Banda 2023 · M7,7 · Z6 · Laut Banda–Maluku", "lat": -7.35, "lon": 130.18, "depth": 121.0, "tanggal_utc": "9 Jan 2023", "event_id": "BMKG-20230109174734-001"},
    {"label": "Gempa Ambon 2019 · M6,6 · Z6 · Laut Banda–Maluku", "lat": -3.43, "lon": 128.44, "depth": 16.0, "tanggal_utc": "25 Sep 2019", "event_id": "BMKG-20190925234645-001"},
    {"label": "Gempa Manokwari 2009 · M7,9 · Z7 · Papua", "lat": -0.54, "lon": 132.89, "depth": 17.0, "tanggal_utc": "3 Jan 2009", "event_id": "BMKG-20090103194355-001"},
    {"label": "Gempa Jayapura 2023 · M5,5 · Z7 · Papua", "lat": -2.49, "lon": 140.69, "depth": 10.0, "tanggal_utc": "9 Feb 2023", "event_id": "BMKG-20230209062759-001"},
]
