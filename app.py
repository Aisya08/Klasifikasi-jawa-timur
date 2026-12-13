import io
import os
import tempfile
import numpy as np
import pandas as pd
import geopandas as gpd
import folium
import plotly.express as px
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.mask import mask
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject
from scipy.ndimage import distance_transform_edt
import streamlit as st
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(
    page_title="Klasifikasi Tutupan Lahan Jawa Timur",
    layout="wide",
)

# ============================================================================
# KONFIGURASI WARNA & KELAS (5 KELAS TUTUPAN LAHAN)
# ============================================================================
KELAS_WARNA = {
    "Built-up": "#e74c3c",     # Merah - Bangunan
    "Farmland": "#f1c40f",     # Kuning - Lahan Pertanian / Sawah
    "Water body": "#3498db",   # Biru - Lautan, Danau, Perairan
    "Forest": "#2ecc71",       # Hijau Cerah - Hutan Daratan
    "Mangrove": "#9b59b6",     # Ungu - Hutan Mangrove
}

KELAS_LABEL = {
    "Built-up": "🟥 Built-up",
    "Farmland": "🟨 Farmland",
    "Water body": "🟦 Water body",
    "Forest": "🟩 Forest",
    "Mangrove": "🟪 Mangrove",
}

KELAS_DESKRIPSI = {
    "Built-up": "Bangunan, permukiman, kawasan industri, dan infrastruktur",
    "Farmland": "Lahan pertanian, sawah irigasi, dan area budidaya tanaman",
    "Water body": "Lautan, selat, danau, waduk, dan sungai besar",
    "Forest": "Hutan daratan dataran tinggi & pegunungan Jawa Timur",
    "Mangrove": "Hutan mangrove ekosistem pesisir & muara berair",
}

# Nilai spektral default (Band 8A, Band 11, Band 4) per kelas untuk mode pratinjau
# saat GeoJSON ROI tidak memiliki atribut spektral dan belum ada file TIF/CSV.
DEFAULT_SPEKTRAL_KELAS = {
    "Built-up": (0.17, 0.27, 0.17),
    "Farmland": (0.36, 0.18, 0.07),
    "Water body": (0.02, 0.01, 0.04),
    "Forest": (0.42, 0.16, 0.04),
    "Mangrove": (0.30, 0.09, 0.05),
}

FITUR_COLS = ["B8A", "B11", "B4", "NDVI_8A", "LSWI", "NDBI", "Rasio_8A_11"]


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    hex_clean = hex_color.lstrip("#")
    return tuple(int(hex_clean[i : i + 2], 16) for i in (0, 2, 4))


def hitung_indeks_spektral(df: pd.DataFrame) -> pd.DataFrame:
    eps = 1e-6
    out = df.copy()
    out["NDVI_8A"] = (out["B8A"] - out["B4"]) / (out["B8A"] + out["B4"] + eps)
    out["LSWI"] = (out["B8A"] - out["B11"]) / (out["B8A"] + out["B11"] + eps)
    out["NDBI"] = (out["B11"] - out["B8A"]) / (out["B11"] + out["B8A"] + eps)
    out["Rasio_8A_11"] = out["B8A"] / (out["B11"] + eps)
    return out


def buat_sampel_sintetis_dari_geojson(gdf: gpd.GeoDataFrame, n_per_poligon: int = 80) -> pd.DataFrame:
    """
    Mode pratinjau: membangkitkan sampel latihan berdistribusi normal di sekitar
    nilai spektral tiap poligon GeoJSON, atau menggunakan nilai spektral default
    per kelas jika GeoJSON tidak memiliki kolom B8A, B11, dan B4.
    """
    rng = np.random.default_rng(42)
    rows = []
    for _, row in gdf.iterrows():
        kelas = row["kelas"]
        def_b8a, def_b11, def_b4 = DEFAULT_SPEKTRAL_KELAS.get(kelas, (0.20, 0.15, 0.08))

        b8a = float(row["B8A"]) if ("B8A" in row and pd.notna(row["B8A"])) else def_b8a
        b11 = float(row["B11"]) if ("B11" in row and pd.notna(row["B11"])) else def_b11
        b4 = float(row["B4"]) if ("B4" in row and pd.notna(row["B4"])) else def_b4

        for _ in range(n_per_poligon):
            rows.append({
                "B8A": np.clip(b8a + rng.normal(0, 0.018), 0.005, 0.8),
                "B11": np.clip(b11 + rng.normal(0, 0.015), 0.005, 0.8),
                "B4": np.clip(b4 + rng.normal(0, 0.012), 0.005, 0.8),
                "kelas": kelas,
            })
    return pd.DataFrame(rows)


def ekstrak_sampel_dari_tif(tif_bytes: bytes, gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Mengekstrak piksel asli Band 1 (B8A), Band 2 (B11), dan Band 3 (B4) dari
    citra GeoTIFF Sentinel-2A di dalam setiap poligon ROI pada gdf menggunakan
    rasterio.mask.mask.
    """
    chunks = []
    with MemoryFile(tif_bytes) as memfile:
        with memfile.open() as src:
            if src.count < 3:
                raise ValueError(
                    f"File TIF harus memiliki minimal 3 band (Band 1=B8A, Band 2=B11, Band 3=B4). "
                    f"Ditemukan {src.count} band."
                )

            gdf_proj = gdf
            if src.crs is not None and gdf.crs != src.crs:
                gdf_proj = gdf.to_crs(src.crs)

            nodata = src.nodata
            for _, row in gdf_proj.iterrows():
                if row.geometry is None or row.geometry.is_empty:
                    continue
                geom = [row.geometry.__geo_interface__]
                try:
                    out_img, _ = mask(src, geom, crop=True, filled=False)
                except ValueError:
                    # Poligon tidak bertampalan dengan cakupan raster TIF
                    continue

                b8a_ma = out_img[0]
                b11_ma = out_img[1]
                b4_ma = out_img[2]

                valid = (
                    (~np.ma.getmaskarray(b8a_ma))
                    & (~np.ma.getmaskarray(b11_ma))
                    & (~np.ma.getmaskarray(b4_ma))
                )
                v8a = np.asarray(b8a_ma.data[valid], dtype=np.float64)
                v11 = np.asarray(b11_ma.data[valid], dtype=np.float64)
                v4 = np.asarray(b4_ma.data[valid], dtype=np.float64)

                keep = np.isfinite(v8a) & np.isfinite(v11) & np.isfinite(v4)
                if nodata is not None and not np.isnan(nodata):
                    keep &= (v8a != nodata) & (v11 != nodata) & (v4 != nodata)
                # Abaikan piksel padding nol di luar batas area klip
                keep &= ~((v8a == 0) & (v11 == 0) & (v4 == 0))

                # Pure-pixel filtering agar piksel campuran tidak membingungkan model
                kelas = row["kelas"]
                ndvi = (v8a - v4) / (v8a + v4 + 1e-6)
                ndbi = (v11 - v8a) / (v11 + v8a + 1e-6)
                lswi = (v8a - v11) / (v8a + v11 + 1e-6)

                if kelas == "Built-up":
                    keep &= (ndvi < 0.34) & (v11 > 0.14) & (ndbi > -0.02)
                elif kelas == "Farmland":
                    keep &= (ndvi >= 0.34) & (ndvi <= 0.68) & (ndbi < 0.03)
                elif kelas == "Water body":
                    keep &= (v8a < 0.12) & (v11 < 0.10)
                elif kelas == "Forest":
                    keep &= (ndvi > 0.65) & (v4 < 0.055)
                elif kelas == "Mangrove":
                    keep &= (ndvi > 0.40) & (lswi > 0.15) & (v11 < 0.16)

                if np.any(keep):
                    chunks.append(
                        pd.DataFrame({
                            "B8A": v8a[keep],
                            "B11": v11[keep],
                            "B4": v4[keep],
                            "kelas": kelas,
                        })
                    )

    if not chunks:
        return pd.DataFrame(columns=["B8A", "B11", "B4", "kelas"])
    return pd.concat(chunks, ignore_index=True)


def klasifikasikan_tif_ke_layers(
    tif_bytes: bytes,
    clf: RandomForestClassifier,
    max_dim: int = 1500,
) -> tuple[dict, list[list[float]], pd.DataFrame]:
    """
    Membaca seluruh piksel Band 1 (B8A), Band 2 (B11), Band 3 (B4) dari TIF,
    menyelaraskan ke EPSG:4326 untuk Leaflet, melakukan klasifikasi Random Forest,
    dan menghasilkan 5 layer RGBA ImageOverlay (1 per kelas) beserta ringkasan.
    """
    with MemoryFile(tif_bytes) as memfile:
        with memfile.open() as src:
            if src.count < 3:
                raise ValueError("File TIF harus memiliki minimal 3 band (B8A, B11, B4).")

            src_nodata = src.nodata
            need_reproject = (
                src.crs is not None and src.crs.to_epsg() != 4326
            ) or (src.transform.e > 0)

            if need_reproject and src.crs is not None:
                dst_transform, dst_w, dst_h = calculate_default_transform(
                    src.crs, "EPSG:4326", src.width, src.height, *src.bounds
                )
                scale = min(1.0, max_dim / max(dst_w, dst_h))
                if scale < 1.0:
                    dst_w = max(1, int(round(dst_w * scale)))
                    dst_h = max(1, int(round(dst_h * scale)))
                    dst_transform, dst_w, dst_h = calculate_default_transform(
                        src.crs, "EPSG:4326", src.width, src.height, *src.bounds,
                        dst_width=dst_w, dst_height=dst_h,
                    )

                bands = np.full((3, dst_h, dst_w), np.nan, dtype=np.float32)
                for i in range(3):
                    reproject(
                        source=rasterio.band(src, i + 1),
                        destination=bands[i],
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=src_nodata,
                        dst_transform=dst_transform,
                        dst_crs="EPSG:4326",
                        dst_nodata=np.nan,
                        resampling=Resampling.nearest,
                    )

                left, top = dst_transform * (0, 0)
                right, bottom = dst_transform * (dst_w, dst_h)
            else:
                scale = min(1.0, max_dim / max(src.width, src.height))
                dst_w = max(1, int(round(src.width * scale))) if scale < 1.0 else src.width
                dst_h = max(1, int(round(src.height * scale))) if scale < 1.0 else src.height
                bands = src.read(
                    [1, 2, 3],
                    out_shape=(3, dst_h, dst_w),
                    resampling=Resampling.nearest,
                ).astype(np.float32)
                if src_nodata is not None and not np.isnan(src_nodata):
                    bands[bands == src_nodata] = np.nan
                left, bottom, right, top = src.bounds
                dst_transform = from_bounds(left, bottom, right, top, dst_w, dst_h)

    tif_bounds = [[float(bottom), float(left)], [float(top), float(right)]]
    b8a, b11, b4 = bands[0], bands[1], bands[2]

    valid = np.isfinite(b8a) & np.isfinite(b11) & np.isfinite(b4)
    valid &= ~((b8a == 0) & (b11 == 0) & (b4 == 0))

    kelas_list = list(KELAS_WARNA.keys())
    kelas_to_idx = {k: idx for idx, k in enumerate(kelas_list)}
    pred_idx = np.full((dst_h, dst_w), -1, dtype=np.int16)

    # Siapkan mask garis pantai daratan agar:
    # 1) Area laut lepas (nodata di luar daratan) terisi sebagai Water body
    # 2) Mangrove dibatasi tepat di bibir pantai / tepi air pesisir (<= 0.85 km)
    land_mask = None
    sea_true = None
    dist_true_sea_km = None
    px_km = abs(float(dst_transform.a)) * 111.32
    land_mask_path = os.path.join(os.path.dirname(__file__), "batas_daratan_jatim.geojson")
    if os.path.exists(land_mask_path):
        gdf_land = gpd.read_file(land_mask_path)
        if not gdf_land.empty:
            if gdf_land.crs is None:
                gdf_land = gdf_land.set_crs(epsg=4326)
            elif gdf_land.crs.to_epsg() != 4326:
                gdf_land = gdf_land.to_crs(epsg=4326)
            land_mask = rasterize(
                [(g, 1) for g in gdf_land.geometry if g is not None and not g.is_empty],
                out_shape=(dst_h, dst_w),
                transform=dst_transform,
                fill=0,
                dtype=np.uint8,
            )
            sea_true = (~valid) & (land_mask == 0)
            dist_true_sea_km = distance_transform_edt(~sea_true) * px_km

    n_valid = int(np.sum(valid))
    if n_valid > 0:
        df_pix = pd.DataFrame({
            "B8A": b8a[valid].astype(np.float64),
            "B11": b11[valid].astype(np.float64),
            "B4": b4[valid].astype(np.float64),
        })
        df_pix_feat = hitung_indeks_spektral(df_pix)
        X_pix = df_pix_feat[FITUR_COLS]

        classes = list(clf.classes_)
        has_mangrove = "Mangrove" in classes
        mang_col = classes.index("Mangrove") if has_mangrove else -1
        wat_col = classes.index("Water body") if "Water body" in classes else -1
        valid_ndvi = df_pix_feat["NDVI_8A"].to_numpy()
        valid_lswi = df_pix_feat["LSWI"].to_numpy()
        valid_b11 = df_pix_feat["B11"].to_numpy()
        valid_b8a = df_pix_feat["B8A"].to_numpy()

        # Prediksi probabilitas per batch
        batch_size = 200_000
        probs_chunks = []
        for start in range(0, n_valid, batch_size):
            end = min(start + batch_size, n_valid)
            probs_chunks.append(clf.predict_proba(X_pix.iloc[start:end]))
        probs = np.vstack(probs_chunks)

        # Hitung jarak terhadap garis pantai asli & tepi air pesisir
        dist_cw_valid = None
        if sea_true is not None and dist_true_sea_km is not None:
            coastal_water = sea_true.copy()
            if wat_col >= 0:
                water_grid = np.zeros((dst_h, dst_w), dtype=bool)
                water_grid[valid] = np.argmax(probs, axis=1) == wat_col
                coastal_water |= water_grid & (dist_true_sea_km <= 1.0)
            dist_cw = distance_transform_edt(~coastal_water) * px_km
            dist_cw_valid = dist_cw[valid]

        if has_mangrove and dist_cw_valid is not None and len(classes) > 1:
            allow_mang = (
                (dist_cw_valid <= 0.80)
                & (valid_ndvi > 0.35)
                & (valid_lswi > 0.16)
                & (valid_b11 < 0.17)
                & (valid_b8a > 0.09)
            )
            probs[~allow_mang, mang_col] = 0.0
            row_sums = probs.sum(axis=1, keepdims=True)
            probs = np.divide(probs, row_sums, out=probs, where=row_sums > 0)

        best_idx = np.argmax(probs, axis=1)
        best_prob = probs[np.arange(len(best_idx)), best_idx]
        labels = np.where(best_prob >= 0.40, np.array(classes)[best_idx], "")

        # Pastikan kanopi vegetasi basah tepat di pinggir air/bibir pantai terpetakan sebagai Mangrove
        if has_mangrove and dist_cw_valid is not None:
            shoreline_mang = (
                (dist_cw_valid <= 0.65)
                & (valid_ndvi > 0.40)
                & (valid_lswi > 0.20)
                & (valid_b11 < 0.16)
                & (valid_b8a > 0.10)
                & (labels != "Water body")
                & (labels != "Built-up")
            )
            labels[shoreline_mang] = "Mangrove"

        preds_all = np.array([kelas_to_idx.get(p, -1) for p in labels], dtype=np.int16)
        pred_idx[valid] = preds_all

    if sea_true is not None:
        pred_idx[sea_true] = kelas_to_idx["Water body"]

    n_total = int(np.sum(pred_idx >= 0))
    overlays = {}
    summary_rows = []
    for idx, (kelas, hex_warna) in enumerate(KELAS_WARNA.items()):
        mask_k = pred_idx == idx
        count_k = int(np.sum(mask_k))
        persen_k = (count_k / n_total * 100.0) if n_total > 0 else 0.0

        rgba = np.zeros((dst_h, dst_w, 4), dtype=np.uint8)
        if count_k > 0:
            r, g, b = hex_to_rgb(hex_warna)
            rgba[mask_k, 0] = r
            rgba[mask_k, 1] = g
            rgba[mask_k, 2] = b
            rgba[mask_k, 3] = 210

        overlays[kelas] = {
            "rgba": rgba,
            "count": count_k,
            "persen": persen_k,
        }
        summary_rows.append({
            "Kelas": kelas,
            "Jumlah_Piksel": count_k,
            "Persentase (%)": round(persen_k, 2),
        })

    return overlays, tif_bounds, pd.DataFrame(summary_rows)


@st.cache_data(show_spinner=False)
def jalankan_pipeline_klasifikasi(
    tif_bytes: bytes | None,
    csv_bytes: bytes | None,
    gdf_json: str,
) -> dict:
    """
    Menjalankan ekstraksi piksel, pelatihan Random Forest, dan klasifikasi seluruh
    piksel TIF (dengan cache agar filter layer di sidebar berjalan instan).
    """
    gdf_local = gpd.read_file(io.StringIO(gdf_json))
    if gdf_local.crs is None:
        gdf_local = gdf_local.set_crs(epsg=4326)
    elif gdf_local.crs.to_epsg() != 4326:
        gdf_local = gdf_local.to_crs(epsg=4326)

    result = {
        "source_mode": None,
        "status_level": "info",
        "status_msg": "",
        "n_samples": 0,
        "acc": None,
        "fi_df": None,
        "mean_bands": None,
        "report": None,
        "gdf_pred": None,
        "overlays_tif": None,
        "tif_bounds": None,
        "tif_summary_df": None,
    }

    df_train = None
    if csv_bytes is not None:
        df_train = pd.read_csv(io.BytesIO(csv_bytes))
        result["source_mode"] = "csv"
        result["status_level"] = "success"
        result["status_msg"] = f"Menggunakan dataset CSV unggahan: {len(df_train):,} baris sampel."
    elif tif_bytes is not None:
        df_train = ekstrak_sampel_dari_tif(tif_bytes, gdf_local)
        if df_train.empty:
            result["status_level"] = "warning"
            result["status_msg"] = (
                "Tidak ada piksel valid yang berhasil diekstrak dari file TIF di dalam poligon ROI. "
                "Pastikan cakupan area TIF bertampalan dengan ROI Jawa Timur."
            )
            return result
        result["source_mode"] = "tif"
        result["status_level"] = "success"
        result["status_msg"] = f"Berhasil mengekstrak {len(df_train):,} piksel asli dari citra GeoTIFF."
    else:
        if "kelas" in gdf_local.columns:
            df_train = buat_sampel_sintetis_dari_geojson(gdf_local, n_per_poligon=120)
            result["source_mode"] = "preview"
            result["status_level"] = "info"
            result["status_msg"] = (
                f"Mode pratinjau: menggunakan {len(df_train):,} sampel spektral sintetis dari ROI GeoJSON. "
                "Unggah file GeoTIFF (.tif) Sentinel-2A di sidebar untuk pelatihan otomatis dari piksel satelit asli."
            )
        else:
            result["status_level"] = "warning"
            result["status_msg"] = "GeoJSON tidak memiliki kolom 'kelas'. Unggah GeoJSON ROI yang valid atau CSV sampel."
            return result

    if not {"B8A", "B11", "B4", "kelas"}.issubset(df_train.columns):
        result["status_level"] = "warning"
        result["status_msg"] = "Dataset pelatihan harus memiliki kolom B8A, B11, B4, dan kelas."
        return result

    df_feat = hitung_indeks_spektral(df_train).dropna(subset=FITUR_COLS + ["kelas"])
    class_counts = df_feat["kelas"].value_counts()
    if len(df_feat) < 10 or len(class_counts) < 2:
        result["status_level"] = "warning"
        result["status_msg"] = "Sampel pelatihan tidak mencukupi untuk melatih model (minimal 2 kelas dan 10 piksel)."
        return result

    # Seimbangkan jumlah sampel per kelas agar Farmland/Forest tidak mendominasi batas keputusan model
    min_per_kelas = int(class_counts.min())
    if min_per_kelas >= 5:
        df_feat = pd.concat(
            [grp.sample(n=min_per_kelas, random_state=42) for _, grp in df_feat.groupby("kelas")],
            ignore_index=True,
        )
        class_counts = df_feat["kelas"].value_counts()

    X = df_feat[FITUR_COLS]
    y = df_feat["kelas"]
    can_stratify = bool((class_counts >= 2).all() and len(df_feat) * 0.2 >= len(class_counts))
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if can_stratify else None,
    )

    clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    result["n_samples"] = len(df_feat)
    result["acc"] = accuracy_score(y_test, y_pred)
    result["fi_df"] = pd.DataFrame({
        "Fitur": FITUR_COLS,
        "Importance": clf.feature_importances_,
    }).sort_values("Importance", ascending=True)
    result["mean_bands"] = df_feat.groupby("kelas")[["B8A", "B11", "B4"]].mean().reset_index()
    result["report"] = classification_report(y_test, y_pred, zero_division=0)

    if {"B8A", "B11", "B4"}.issubset(gdf_local.columns):
        gdf_feat = hitung_indeks_spektral(gdf_local[["B8A", "B11", "B4"]])
        result["gdf_pred"] = clf.predict(gdf_feat[FITUR_COLS]).tolist()

    if tif_bytes is not None:
        overlays_tif, tif_bounds, tif_summary_df = klasifikasikan_tif_ke_layers(tif_bytes, clf)
        result["overlays_tif"] = overlays_tif
        result["tif_bounds"] = tif_bounds
        result["tif_summary_df"] = tif_summary_df

    return result


# ============================================================================
# HEADER & SIDEBAR
# ============================================================================
st.title("Pemetaan & Klasifikasi Tutupan Lahan Provinsi Jawa Timur")
st.caption("Berbasis Citra Satelit Sentinel-2A (Band 8A – 11 – 4) | Alur: Ambil → Proses → Klasifikasi → Informasi")

with st.sidebar:
    st.header("1. Ambil Data (Input)")
    uploaded_tif = st.file_uploader(
        "Unggah Citra GeoTIFF Sentinel-2A Jawa Timur (.tif)",
        type=["tif", "tiff"],
        help="Opsional jika sentinel2_jatim_8a_11_4.tif sudah tersedia di workspace. Band 1=B8A, Band 2=B11, Band 3=B4.",
    )
    uploaded_geojson = st.file_uploader(
        "Unggah Layer GeoJSON ROI Jawa Timur",
        type=["geojson", "json"],
        help="Pastikan GeoJSON memiliki kolom atribut 'kelas' (Built-up, Farmland, Water body, Forest, Mangrove).",
    )
    uploaded_csv = st.file_uploader(
        "Unggah CSV Sampel Piksel GEE (Opsional)",
        type=["csv"],
        help="Opsional jika sudah memiliki CSV sampel piksel dari Google Earth Engine (kolom: B8A, B11, B4, kelas).",
    )

    st.divider()
    st.header("2. Filter Layer Peta (Leaflet)")
    st.write("Pilih layer yang ingin langsung dicentang/tampil di peta satelit:")
    default_visible = st.multiselect(
        "Layer Aktif Awal",
        options=list(KELAS_WARNA.keys()),
        default=["Farmland"],
        help="Anda juga dapat mencentang/menghapus centang langsung melalui Layer Control di pojok kanan atas peta Leaflet.",
    )

# ============================================================================
# MUAT DATA GEOJSON ROI & CITRA GEOTIFF (DEFAULT WORKSPACE ATAU UNGGAHAN)
# ============================================================================
if uploaded_geojson is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".geojson") as tmp:
        tmp.write(uploaded_geojson.getvalue())
        tmp_path = tmp.name
    gdf = gpd.read_file(tmp_path)
    os.remove(tmp_path)
    sumber_geo = "GeoJSON Unggahan Pengguna"
else:
    default_geo_path = os.path.join(os.path.dirname(__file__), "sample_jatim_5kelas.geojson")
    gdf = gpd.read_file(default_geo_path)
    sumber_geo = "ROI Jawa Timur Bawaan (25 Poligon Multi-Kabupaten)"

if gdf.crs is None:
    gdf = gdf.set_crs(epsg=4326)
elif gdf.crs.to_epsg() != 4326:
    gdf = gdf.to_crs(epsg=4326)

default_tif_path = os.path.join(os.path.dirname(__file__), "sentinel2_jatim_8a_11_4.tif")
if uploaded_tif is not None:
    tif_bytes = uploaded_tif.getvalue()
    sumber_tif = f"TIF Unggahan Pengguna ({uploaded_tif.name})"
elif os.path.exists(default_tif_path):
    with open(default_tif_path, "rb") as f:
        tif_bytes = f.read()
    sumber_tif = "sentinel2_jatim_8a_11_4.tif (Citra Sentinel-2A Jawa Timur Default)"
else:
    tif_bytes = None
    sumber_tif = None

csv_bytes = uploaded_csv.getvalue() if uploaded_csv is not None else None

# ============================================================================
# TAB ALUR KERJA: BUSINESS UNDERSTANDING → PROSES → KLASIFIKASI → INFORMASI
# ============================================================================
tab_bu, tab_proses, tab_peta = st.tabs([
    "Business Understanding",
    "Proses & Klasifikasi (Band 8A-11-4)",
    "Peta Satelit Leaflet & Informasi",
])

with tab_bu:
    st.subheader("Business Understanding & Tujuan Proyek")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(
            """
            **Latar Belakang:** Provinsi Jawa Timur memiliki dinamika tutupan lahan yang sangat cepat,
            mulai dari perluasan kawasan perkotaan dan industri (*Built-up*), penyusutan lahan sawah produktif
            (*Farmland*), hingga tekanan pada ekosistem pesisir **Hutan Mangrove** dan **Hutan Daratan**.

            **Tujuan Utama:**
            1. Memetakan permukaan bumi wilayah **Jawa Timur** menggunakan citra satelit **Sentinel-2A**.
            2. Membangun model klasifikasi *machine learning* untuk membedakan **5 kelas tutupan lahan** secara akurat.
            3. Memanfaatkan kombinasi spektral **Band 8A – Band 11 – Band 4** agar **Hutan Mangrove** (pesisir berair)
               dapat dipisahkan dengan jelas dari **Hutan Daratan** biasa.
            4. Menyajikan hasil ekstraksi dan klasifikasi piksel TIF ke dalam 5 layer **ImageOverlay Leaflet** yang dapat difilter per kelas.
            """
        )
    with col2:
        st.info(
            "**Alur Sistem:**\n"
            "1. **Ambil:** Citra Sentinel-2A Jatim (.tif) & GeoJSON ROI\n"
            "2. **Proses:** Ekstraksi piksel Band 8A, 11, 4 + indeks NDVI/LSWI/NDBI\n"
            "3. **Klasifikasi:** Random Forest 5 kelas pada piksel asli TIF\n"
            "4. **Informasi:** 5 layer ImageOverlay Leaflet & statistik tutupan lahan"
        )

    st.markdown("#### Definisi 5 Kelas Tutupan Lahan")
    df_kelas = pd.DataFrame([
        {"Kelas": k, "Warna Layer": KELAS_WARNA[k], "Deskripsi": v}
        for k, v in KELAS_DESKRIPSI.items()
    ])
    st.dataframe(df_kelas, use_container_width=True, hide_index=True)

pipeline_res = None
with tab_proses:
    st.subheader("Proses Ekstraksi Fitur (Band 8A–11–4) & Klasifikasi Model")

    try:
        with st.spinner("Memproses ekstraksi piksel, pelatihan Random Forest, dan klasifikasi citra..."):
            pipeline_res = jalankan_pipeline_klasifikasi(tif_bytes, csv_bytes, gdf.to_json())
    except Exception as err:
        st.error(f"Gagal memproses klasifikasi citra TIF: {err}")

    if pipeline_res is not None:
        msg = pipeline_res["status_msg"]
        if pipeline_res["source_mode"] == "tif" and sumber_tif is not None:
            msg = f"{msg} Sumber citra: {sumber_tif} | ROI: {sumber_geo}."

        if pipeline_res["status_level"] == "success":
            st.success(msg)
        elif pipeline_res["status_level"] == "warning":
            st.warning(msg)
        else:
            st.info(msg)

        if pipeline_res["acc"] is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Sampel Latih & Uji", f"{pipeline_res['n_samples']:,} piksel")
            m2.metric("Akurasi Model (Random Forest)", f"{pipeline_res['acc'] * 100:.2f}%")
            m3.metric("Jumlah Fitur Spektral", f"{len(FITUR_COLS)} fitur (B8A-11-4 + Indeks)")

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Feature Importance (Kontribusi Band & Indeks)**")
                fig_fi = px.bar(pipeline_res["fi_df"], x="Importance", y="Fitur", orientation="h")
                st.plotly_chart(fig_fi, use_container_width=True)

            with c_right:
                st.markdown("**Perbandingan Rata-rata Band 8A – 11 – 4 per Kelas**")
                mean_bands = pipeline_res["mean_bands"]
                fig_band = px.bar(
                    mean_bands.melt(id_vars="kelas", var_name="Band", value_name="Reflektansi"),
                    x="kelas", y="Reflektansi", color="Band", barmode="group",
                )
                st.plotly_chart(fig_band, use_container_width=True)

            with st.expander("Lihat Classification Report Lengkap"):
                st.text(pipeline_res["report"])

            if pipeline_res["gdf_pred"] is not None:
                gdf["prediksi_model"] = pipeline_res["gdf_pred"]

            if pipeline_res["overlays_tif"] is not None:
                st.info("Klasifikasi seluruh piksel TIF selesai dan siap ditampilkan pada tab Peta Satelit Leaflet & Informasi.")

overlays_tif = pipeline_res["overlays_tif"] if pipeline_res else None
tif_bounds = pipeline_res["tif_bounds"] if pipeline_res else None
tif_summary_df = pipeline_res["tif_summary_df"] if pipeline_res else None

with tab_peta:
    st.subheader("Overlay Layer Klasifikasi di Atas Citra Satelit (Leaflet)")
    st.write(
        "Gunakan panel **Layer Control** di pojok kanan atas peta (ikon tumpukan layer) untuk mencentang "
        "hanya kelas tertentu — misalnya **Farmland (Sawah)** saja."
    )

    # Pusat dan batas pandang peta difokuskan khusus pada Provinsi Jawa Timur
    JATIM_BOUNDS = [[-8.85, 110.95], [-6.65, 114.70]]
    m = folium.Map(
        location=[-7.72, 112.75],
        zoom_start=8,
        min_zoom=8,
        max_zoom=18,
        min_lat=-9.05,
        max_lat=-6.45,
        min_lon=110.75,
        max_lon=114.95,
        max_bounds=True,
        control_scale=True,
        tiles=None,
    )

    # Basemap Citra Satelit
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Citra Satelit (Esri)",
        overlay=False,
        control=True,
    ).add_to(m)

    folium.TileLayer(
        tiles="OpenStreetMap",
        name="Peta Jalan (OSM)",
        overlay=False,
        control=True,
    ).add_to(m)

    # Jika TIF berhasil diklasifikasikan, tampilkan 5 layer ImageOverlay hasil klasifikasi
    if overlays_tif is not None and tif_bounds is not None:
        for kelas, info in overlays_tif.items():
            fg_tif = folium.FeatureGroup(
                name=KELAS_LABEL[kelas],
                show=(kelas in default_visible),
            )
            folium.raster_layers.ImageOverlay(
                image=info["rgba"],
                bounds=tif_bounds,
                opacity=0.85,
                interactive=False,
                cross_origin=False,
                zindex=2,
            ).add_to(fg_tif)
            fg_tif.add_to(m)
        m.fit_bounds(tif_bounds)
    else:
        m.fit_bounds(JATIM_BOUNDS)

    # Jika tidak ada TIF (mode pratinjau), tampilkan layer GeoJSON per kelas
    if overlays_tif is None:
        tooltip_fields = [c for c in ["kelas", "wilayah", "prediksi_model", "B8A", "B11", "B4"] if c in gdf.columns]
        for kelas, warna in KELAS_WARNA.items():
            subset = gdf[gdf["kelas"] == kelas]
            if not subset.empty:
                fg = folium.FeatureGroup(
                    name=KELAS_LABEL[kelas],
                    show=(kelas in default_visible),
                )
                folium.GeoJson(
                    subset,
                    style_function=lambda _, c=warna: {
                        "fillColor": c,
                        "color": "#ffffff",
                        "weight": 1.5,
                        "fillOpacity": 0.65,
                    },
                    tooltip=folium.GeoJsonTooltip(fields=tooltip_fields) if tooltip_fields else None,
                ).add_to(fg)
                fg.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    st_folium(m, use_container_width=True, height=560, returned_objects=[])

    if overlays_tif is not None:
        st.caption(
            "Catatan ekologis & keyakinan model: Piksel dengan probabilitas kelas ter-normalisasi >= 40% ditampilkan pada peta "
            "(piksel yang terlalu meragukan dibiarkan transparan). Kelas 🟪 Mangrove ditempatkan tepat di bibir pantai & tepi air pesisir "
            "(<= 0.8 km dari laut/perairan pesisir, NDVI > 0.35, LSWI > 0.16), dan area laut lepas dilengkapi mask garis pantai pada 🟦 Water body."
        )

    if tif_summary_df is not None:
        st.markdown("#### Distribusi Kelas Hasil Klasifikasi Citra TIF")
        st.dataframe(tif_summary_df, use_container_width=True, hide_index=True)
    else:
        # Ringkasan Luas Relatif (UTM 49S - Jawa Timur) pada mode pratinjau
        st.markdown("#### Informasi Ringkas Poligon Digitasi Jawa Timur")
        gdf_utm = gdf.to_crs(epsg=32749)
        gdf["luas_ha"] = gdf_utm.geometry.area / 10000.0
        ringkasan = gdf.groupby("kelas").agg(
            Jumlah_Poligon=("geometry", "count"),
            Total_Luas_Ha=("luas_ha", "sum"),
        ).reset_index()
        ringkasan["Total_Luas_Ha"] = ringkasan["Total_Luas_Ha"].round(2)
        st.dataframe(ringkasan, use_container_width=True, hide_index=True)
