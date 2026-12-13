import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def hitung_fitur_spektral(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung indeks spektral turunan dari Band 8A, Band 11, dan Band 4.
    Kombinasi ini efektif membedakan Hutan Mangrove (LSWI lebih tinggi / B11 lebih rendah
    karena substrat berair) dari Hutan Daratan biasa.
    """
    eps = 1e-6
    out = df.copy()
    out["NDVI_8A"] = (out["B8A"] - out["B4"]) / (out["B8A"] + out["B4"] + eps)
    out["LSWI"] = (out["B8A"] - out["B11"]) / (out["B8A"] + out["B11"] + eps)
    out["NDBI"] = (out["B11"] - out["B8A"]) / (out["B11"] + out["B8A"] + eps)
    out["Rasio_8A_11"] = out["B8A"] / (out["B11"] + eps)
    return out


def ekstrak_dari_tif_dan_geojson(tif_path: str, geojson_path: str, label_col: str = "kelas") -> pd.DataFrame:
    """
    Ekstrak piksel Band 8A, Band 11, Band 4 dari file GeoTIFF Sentinel-2A
    berdasarkan poligon digitasi GeoJSON Jawa Timur.
    Asumsi urutan band pada TIF: Band 1 = B8A, Band 2 = B11, Band 3 = B4.
    """
    import rasterio
    from rasterio.mask import mask

    gdf = gpd.read_file(geojson_path)
    rows = []

    with rasterio.open(tif_path) as src:
        if gdf.crs != src.crs:
            gdf = gdf.to_crs(src.crs)

        for _, row in gdf.iterrows():
            geom = [row.geometry.__geo_interface__]
            out_img, _ = mask(src, geom, crop=True, nodata=np.nan)
            b8a = out_img[0].flatten()
            b11 = out_img[1].flatten()
            b4 = out_img[2].flatten()

            valid = (~np.isnan(b8a)) & (~np.isnan(b11)) & (~np.isnan(b4))
            for v8a, v11, v4 in zip(b8a[valid], b11[valid], b4[valid]):
                rows.append({
                    "B8A": float(v8a),
                    "B11": float(v11),
                    "B4": float(v4),
                    label_col: row[label_col],
                })

    return pd.DataFrame(rows)


def latih_dan_simpan_model(df: pd.DataFrame, label_col: str = "kelas", model_path: str = "model_jatim_rf.joblib"):
    """Melatih Random Forest Classifier untuk 5 kelas tutupan lahan Jawa Timur."""
    df_feat = hitung_fitur_spektral(df)
    fitur_cols = ["B8A", "B11", "B4", "NDVI_8A", "LSWI", "NDBI", "Rasio_8A_11"]

    X = df_feat[fitur_cols]
    y = df_feat[label_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    joblib.dump({"model": model, "features": fitur_cols}, model_path)
    return acc, report, cm, model.classes_, model.feature_importances_


if __name__ == "__main__":
    print("Gunakan fungsi ekstrak_dari_tif_dan_geojson() lalu latih_dan_simpan_model() untuk dataset TIF + GeoJSON Jawa Timur.")