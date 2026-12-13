# Klasifikasi Tutupan Lahan Provinsi Jawa Timur (Sentinel-2A & Random Forest)

Aplikasi WebGIS interaktif berbasis **Streamlit** dan **Folium (Leaflet)** untuk memetakan dan mengklasifikasikan **5 kelas tutupan lahan** di **Provinsi Jawa Timur** menggunakan citra satelit **Sentinel-2A** (kombinasi **Band 8A – Band 11 – Band 4**) dan algoritma **Random Forest**.

Aplikasi langsung tampil dalam mode peta satelit *full-screen* yang difokuskan pada wilayah Jawa Timur, dilengkapi **Layer Control** di pojok kanan atas untuk mencentang atau menyembunyikan tiap kelas tutupan lahan secara terpisah (misalnya hanya menampilkan *Farmland / Sawah* saja).

---

## 1. Kelas Tutupan Lahan

| Kelas | Warna Layer | Deskripsi |
| :--- | :--- | :--- |
| **Built-up** | `#e74c3c` (Merah) | Bangunan, permukiman, kawasan industri, dan infrastruktur |
| **Farmland** | `#f1c40f` (Kuning) | Lahan pertanian, sawah irigasi, dan area budidaya tanaman |
| **Water body** | `#3498db` (Biru) | Lautan, selat, danau, waduk, tambak, dan sungai besar |
| **Forest** | `#2ecc71` (Hijau) | Hutan daratan dataran tinggi & pegunungan Jawa Timur |
| **Mangrove** | `#9b59b6` (Ungu) | Hutan mangrove ekosistem pesisir & muara berair |

---

## 2. Alur Kerja & Metodologi

1. **Akuisisi Citra Satelit (`gee_jatim_sentinel2.js`)**
   - Mengambil komposit median citra `COPERNICUS/S2_SR_HARMONIZED` bebas awan (`< 10%`) wilayah Jawa Timur menggunakan **Google Earth Engine (GEE)** dengan **Band 8A (Narrow NIR)**, **Band 11 (SWIR-1)**, dan **Band 4 (Red)**.
   - Menghasilkan file GeoTIFF 3-band: `sentinel2_jatim_8a_11_4.tif` (`1627 × 938` piksel, `EPSG:4326`).

2. **Ekstraksi Piksel ROI & *Pure-Pixel Filtering* (`app.py`)**
   - Mengekstrak piksel asli dari `sentinel2_jatim_8a_11_4.tif` berdasarkan 25 poligon *Region of Interest* (5 poligon per kelas) pada `sample_jatim_5kelas.geojson` menggunakan `rasterio.mask.mask`.
   - Menerapkan *pure-pixel filtering* agar piksel campuran tidak mengaburkan batas antar kelas:
     - **Built-up:** `NDVI_8A < 0.34`, `B11 > 0.14`, `NDBI > -0.02`
     - **Farmland:** `0.34 <= NDVI_8A <= 0.68`, `NDBI < 0.03`
     - **Water body:** `B8A < 0.12`, `B11 < 0.10`
     - **Forest:** `NDVI_8A > 0.65`, `B4 < 0.055`
     - **Mangrove:** `NDVI_8A > 0.40`, `LSWI > 0.15`, `B11 < 0.16`
   - Menyeimbangkan jumlah sampel latih secara merata per kelas (`42` piksel per kelas, total **210 piksel** latih & uji).

3. **Rekayasa 7 Fitur Spektral & Pemodelan**
   - Fitur yang digunakan: `B8A`, `B11`, `B4`, `NDVI_8A`, `LSWI`, `NDBI`, dan `Rasio_8A_11`.
   - Dilatih dengan `RandomForestClassifier` (`n_estimators=250`, `max_depth=12`, `min_samples_leaf=3`, `class_weight="balanced"`), menghasilkan akurasi uji **85.71%** pada split 80/20 *stratified*.

4. **Klasifikasi Peta & Visualisasi Leaflet Full-Screen**
   - Seluruh piksel valid pada GeoTIFF diprediksi menjadi **5 layer `ImageOverlay` PNG transparan** di atas basemap **Citra Satelit (Esri World Imagery)** dan **Peta Jalan (OSM)**.
   - Piksel dengan probabilitas kelas ter-normalisasi `< 40%` dibiarkan transparan agar hanya area yang yakin sesuai kelasnya yang ditandai.
   - Area **laut lepas** (`nodata` di luar daratan) diisi sebagai `Water body` menggunakan mask garis pantai `batas_daratan_jatim.geojson`, dan kelas **Mangrove** dibatasi khusus di zona bibir pantai & tepi air pesisir (`<= 0.80 km` dari perairan pesisir).

---

## 3. Struktur File Proyek

| File | Fungsi |
| :--- | :--- |
| `app.py` | Aplikasi utama Streamlit (full-screen peta Leaflet + pipeline ekstraksi & klasifikasi Random Forest) |
| `sentinel2_jatim_8a_11_4.tif` | Citra Sentinel-2A 3-band (`B8A`, `B11`, `B4`) wilayah Provinsi Jawa Timur |
| `sample_jatim_5kelas.geojson` | 25 poligon ROI tersebar di Jawa Timur (5 poligon untuk setiap kelas) |
| `batas_daratan_jatim.geojson` | Poligon batas daratan/garis pantai untuk pemisahan laut lepas dan zona pesisir |
| `gee_jatim_sentinel2.js` | Skrip Google Earth Engine untuk akuisisi dan ekspor citra Sentinel-2A Jawa Timur |
| `train_model_jatim.py` | Skrip pendukung untuk pelatihan model Random Forest dari file TIF + GeoJSON dan penyimpanan `.joblib` |
| `requirements.txt` | Daftar dependensi Python proyek |
| `Dockerfile` | Konfigurasi image Docker untuk menjalankan aplikasi pada port `8069` |
| `docker-compose.yml` | Konfigurasi Docker Compose dengan mapping port `8069:8069` |
| `.dockerignore` | Mengecualikan `.venv/`, `.git/`, dan cache Python dari build context Docker |
| `.gitignore` | Mengecualikan `.venv/`, `__pycache__/`, `*.pyc`, dan `.DS_Store` dari Git |

---

## 4. Cara Menjalankan Secara Lokal

1. **Clone repository ini:**
   ```bash
   git clone https://github.com/Aisya08/Klasifikasi-jawa-timur.git
   cd Klasifikasi-jawa-timur
   ```

2. **Buat virtual environment & instal dependensi:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```
   Buka `http://localhost:8501` di browser.

---

## 5. Menjalankan dengan Docker (Port 8069)

Menggunakan **Docker Compose**:
```bash
docker compose up -d --build
```

Atau menggunakan **Docker CLI** secara langsung:
```bash
docker build -t klasifikasi-jatim .
docker run -d -p 8069:8069 --name klasifikasi-jatim-streamlit klasifikasi-jatim
```
Setelah berjalan, buka `http://localhost:8069` di browser.

---

## 6. Deploy ke Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io) dan login menggunakan GitHub.
2. Klik **Create app**, lalu pilih:
   - **Repository:** `Aisya08/Klasifikasi-jawa-timur`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Klik **Deploy!**
