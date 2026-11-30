"""
seismic_utils.py
Fungsi bersama untuk NOTEBOOK dan APLIKASI WEB (Streamlit).
Satu sumber kebenaran: pengolahan input di web identik dengan di notebook.
"""
import numpy as np
import pandas as pd

# ---------------- Geometri: proyeksi equirectangular di sekitar Indonesia ----------------
LAT0, LON0 = -2.5, 118.0                             # titik acuan proyeksi (tengah Indonesia)
KM_PER_DEG_LAT = 110.57                              # km per 1 derajat lintang
KM_PER_DEG_LON = 111.32 * np.cos(np.radians(LAT0))   # km per 1 derajat bujur di LAT0
SCALE_KM = 100.0                                     # 1 satuan fitur clustering = 100 km

# ---------------- Rentang input yang didukung (cakupan katalog) ----------------
LAT_RANGE = (-15.0, 8.0)
LON_RANGE = (94.0, 142.0)
DEPTH_RANGE = (0.0, 700.0)
REQUIRED_COLUMNS = ['latitude', 'longitude', 'depth_km']

# ---------------- Kategori ----------------
MAG_EDGES = [4.0, 5.0, 6.0]
MAG_LABELS = ['Kecil (<4,0)', 'Ringan (4,0–4,9)', 'Sedang (5,0–5,9)', 'Kuat (≥6,0)']
DEPTH_EDGES = [70.0, 300.0]
DEPTH_LABELS = ['Dangkal (<70 km)', 'Menengah (70–300 km)', 'Dalam (>300 km)']
CELL_DEG = 0.5   # ukuran sel grid (derajat) untuk fitur kepadatan kejadian historis
MIN_CELL_EVENTS = 5   # di bawah ini, lokasi dianggap minim data historis (hasil = ekstrapolasi)
BASE_FEATURES = ['latitude', 'longitude', 'depth_km', 'log_depth', 'dist_zone_km', 'cell_density_log']


def to_float(v):
    """Konversi aman ke float. Menerima koma desimal ('-6,2'). Gagal -> NaN."""
    if v is None:
        return np.nan
    if isinstance(v, str):
        v = v.strip().replace(',', '.')
        if v == '':
            return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def project_xyz(lat, lon, depth):
    """(lintang, bujur, kedalaman) -> koordinat kartesius 3D dalam satuan 100 km.
    Sumbu x/y = jarak horizontal (km) dari titik acuan, sumbu z = kedalaman (km).
    Ketiga sumbu bersatuan sama (km) sehingga jarak Euclidean = jarak hiposenter."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    depth = np.asarray(depth, dtype=float)
    x = (lon - LON0) * KM_PER_DEG_LON
    y = (lat - LAT0) * KM_PER_DEG_LAT
    return np.column_stack([x, y, depth]) / SCALE_KM


def mag_category(mag):
    """0 = Kecil (<4), 1 = Ringan (4-4,9), 2 = Sedang (5-5,9), 3 = Kuat (>=6)."""
    return np.digitize(np.asarray(mag, dtype=float), MAG_EDGES, right=False)


def depth_class(depth):
    """0 = dangkal (<70 km), 1 = menengah (70-300 km), 2 = dalam (>300 km)."""
    return np.digitize(np.asarray(depth, dtype=float), DEPTH_EDGES, right=False)


def zone_col(z):
    return 'zone_noise' if int(z) == -1 else f'zone_{int(z)}'


def cell_key(lat, lon):
    la = np.floor(np.asarray(lat, dtype=float) / CELL_DEG).astype(int)
    lo = np.floor(np.asarray(lon, dtype=float) / CELL_DEG).astype(int)
    return np.array([f'{a}_{b}' for a, b in zip(la, lo)])


def assign_zone(assigner, X):
    """Tentukan zona untuk titik X (hasil project_xyz).
    - kind 'native': model punya predict() sendiri (K-Means, GMM).
    - kind 'knn'   : model tanpa predict() (DBSCAN, HDBSCAN, Agglomerative) diwakili
                     KNN yang dilatih pada label hasil clustering. Titik yang terlalu jauh
                     dari anggota zona mana pun diberi label -1 (noise) bila diizinkan."""
    X = np.asarray(X, dtype=float)
    model = assigner['model']
    lab = np.asarray(model.predict(X)).astype(int)
    if assigner.get('label_map'):
        lab = pd.Series(lab).map(assigner['label_map']).fillna(-1).astype(int).to_numpy()
    if assigner.get('allow_noise') and assigner.get('threshold') is not None:
        dist, _ = model.kneighbors(X, n_neighbors=1)
        lab = np.where(dist[:, 0] > assigner['threshold'], -1, lab)
    return lab


def centroid_distance_km(X, zones, centroids, zone_ids):
    """Jarak (km) titik ke pusat zonanya; titik noise -> jarak ke pusat zona terdekat."""
    X = np.asarray(X, dtype=float)
    C = np.asarray(centroids, dtype=float)
    d2 = (X ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2 * X @ C.T
    D = np.sqrt(np.clip(d2, 0, None))
    pos = {int(z): i for i, z in enumerate(zone_ids)}
    j = np.array([pos.get(int(z), -1) for z in zones])
    own = np.where(j >= 0, D[np.arange(len(X)), np.clip(j, 0, None)], D.min(axis=1))
    return own * SCALE_KM


def build_features(lat, lon, depth, art):
    """Bangun matriks fitur Random Forest. Dipakai saat training DAN di website."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    depth = np.asarray(depth, dtype=float)
    X = project_xyz(lat, lon, depth)
    zones = assign_zone(art['assigner'], X)
    dens = pd.Series(cell_key(lat, lon)).map(art['cell_density']).fillna(0).to_numpy(dtype=float)
    feats = pd.DataFrame({
        'latitude': lat,
        'longitude': lon,
        'depth_km': depth,
        'log_depth': np.log1p(depth),
        'dist_zone_km': centroid_distance_km(X, zones, art['centroids'], art['zone_ids']),
        'cell_density_log': np.log1p(dens),
    })
    for z in art['zone_onehot_ids']:
        feats[zone_col(z)] = (zones == z).astype(int)
    return feats[art['feature_columns']], zones


def validate_input(lat, lon, depth):
    """Kembalikan daftar pesan kesalahan (list kosong = input valid)."""
    errors = []
    for name, v, (lo, hi) in (('Lintang', lat, LAT_RANGE),
                              ('Bujur', lon, LON_RANGE),
                              ('Kedalaman', depth, DEPTH_RANGE)):
        f = to_float(v)
        if not np.isfinite(f):
            errors.append(f'{name} kosong atau bukan angka.')
        elif not (lo <= f <= hi):
            errors.append(f'{name} = {f:g} di luar rentang yang didukung ({lo:g} s.d. {hi:g}).')
    return errors


def validate_frame(data):
    """Validasi DataFrame unggahan. Return (frame_tervalidasi, kolom_yang_hilang)."""
    cols = {str(c).strip().lower(): c for c in data.columns}
    missing = [c for c in REQUIRED_COLUMNS if c not in cols]
    if missing:
        return None, missing
    raw = pd.DataFrame({c: data[cols[c]].to_numpy() for c in REQUIRED_COLUMNS})
    msgs = ['; '.join(validate_input(a, b, c)) for a, b, c in
            zip(raw['latitude'], raw['longitude'], raw['depth_km'])]
    out = pd.DataFrame({c: [to_float(v) for v in raw[c]] for c in REQUIRED_COLUMNS})
    out['pesan'] = msgs
    out['valid'] = out['pesan'] == ''
    return out, []


def predict(art, lat, lon, depth):
    """Zona seismik + peluang tiap kategori magnitudo untuk satu/banyak lokasi."""
    X, zones = build_features(lat, lon, depth, art)
    rf = art['rf']
    proba = rf.predict_proba(X)
    classes = [int(c) for c in rf.classes_]
    out = pd.DataFrame({'latitude': np.asarray(lat, dtype=float),
                        'longitude': np.asarray(lon, dtype=float),
                        'depth_km': np.asarray(depth, dtype=float)})
    out['zone_id'] = zones
    out['zona'] = [art['zone_names'].get(int(z), 'Di luar zona padat (noise)') for z in zones]
    out['kategori_prediksi'] = [MAG_LABELS[classes[i]] for i in proba.argmax(axis=1)]
    for j, c in enumerate(classes):
        out[f'P({MAG_LABELS[c]})'] = proba[:, j]
    big = [j for j, c in enumerate(classes) if c >= 2]
    out['P(M≥5,0)'] = proba[:, big].sum(axis=1)
    n_hist = np.rint(np.expm1(X['cell_density_log'].to_numpy())).astype(int)
    out['kejadian_historis_sel'] = n_hist
    out['peringatan'] = np.where(n_hist < MIN_CELL_EVENTS,
                                 'Data historis di sekitar lokasi ini sangat sedikit; hasil adalah ekstrapolasi dan tidak andal.', '')
    return out


def example_csv():
    return ('latitude,longitude,depth_km\n'
            '-8.30,116.40,10\n-6.90,107.60,15\n-0.90,119.85,12\n'
            '-7.30,129.00,150\n2.10,126.60,40\n').encode('utf-8')
