// ============================================================================
// Google Earth Engine (GEE) - Akuisisi Citra Sentinel-2A Wilayah Jawa Timur
// Fokus Band: Band 8A (Narrow NIR), Band 11 (SWIR-1), Band 4 (Red)
// Tujuan: Memisahkan 5 kelas tutupan lahan (termasuk Hutan vs Hutan Mangrove)
// ============================================================================

// 1. Ambil Batas Administrasi Provinsi Jawa Timur dari FAO GAUL
var gaul = ee.FeatureCollection("FAO/GAUL/2015/level1");
var jatim = gaul.filter(ee.Filter.eq("ADM1_NAME", "Jawa Timur"));

Map.centerObject(jatim, 8);
Map.addLayer(jatim, {color: "red"}, "Batas Jawa Timur", false);

// 2. Fungsi Cloud Masking menggunakan QA60 pada Sentinel-2A SR Harmonized
function maskS2clouds(image) {
  var qa = image.select("QA60");
  var cloudBitMask = 1 << 10;
  var cirrusBitMask = 1 << 11;
  var mask = qa.bitwiseAnd(cloudBitMask).eq(0)
      .and(qa.bitwiseAnd(cirrusBitMask).eq(0));
  return image.updateMask(mask).divide(10000);
}

// 3. Ambil Koleksi Citra Sentinel-2A Wilayah Jawa Timur (bebas awan < 10%)
var s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
  .filterBounds(jatim)
  .filterDate("2025-01-01", "2026-06-30")
  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 10))
  .map(maskS2clouds);

// Ambil komposit median dan pilih khusus Band 8A, Band 11, Band 4
// Buffer 25 km agar perairan pesisir & Selat Madura ikut terekam untuk kelas Water body
var regionJatim = jatim.geometry().buffer(25000);
var kompositJatim = s2.median()
  .select(["B8A", "B11", "B4"])
  .clip(regionJatim);

// 4. Tampilkan Komposit False Color (B8A - B11 - B4)
// Kombinasi ini membuat Hutan Mangrove (pesisir/berair) tampak lebih gelap/biru-kehijauan
// dibandingkan Hutan Daratan (hijau-oranye cerah).
Map.addLayer(
  kompositJatim,
  {bands: ["B8A", "B11", "B4"], min: 0.02, max: 0.45},
  "Sentinel-2A Jawa Timur (B8A-B11-4)"
);

// 5. Tambahkan Indeks Spektral Turunan dari B8A, B11, B4
var ndvi8a = kompositJatim.normalizedDifference(["B8A", "B4"]).rename("NDVI_8A");
var lswi   = kompositJatim.normalizedDifference(["B8A", "B11"]).rename("LSWI");
var ndbi   = kompositJatim.normalizedDifference(["B11", "B8A"]).rename("NDBI");

var imageFitur = kompositJatim.addBands([ndvi8a, lswi, ndbi]);

// 6. Ekspor Citra GeoTIFF ke Google Drive (untuk diproses di Python / Streamlit)
Export.image.toDrive({
  image: imageFitur.toFloat(),
  description: "Sentinel2A_JawaTimur_B8A_B11_B4",
  folder: "PSD_JawaTimur",
  fileNamePrefix: "sentinel2_jatim_8a_11_4",
  region: regionJatim,
  scale: 30, // Naikkan ke 30m-100m jika ingin ukuran file lebih ringan untuk seluruh Jatim
  crs: "EPSG:4326",
  maxPixels: 1e13
});

// ============================================================================
// CATATAN DIGITASI & SAMPLING BANYAK DATA:
// 1. Buat Geometry Imports di GEE untuk 5 kelas (Built-up, Farmland,
//    Water body, Forest, Mangrove) dengan properti "kelas_id" (0..4)
//    tersebar di berbagai kab/kota di Jawa Timur (Surabaya, Sidoarjo, Malang,
//    Lamongan, Ngawi, Probolinggo, Banyuwangi, Madura, dll).
// 2. Gunakan sampleRegions() agar tiap poligon menghasilkan ratusan-ribuan piksel:
//    var samples = imageFitur.sampleRegions({
//      collection: trainingPolygons,
//      properties: ["kelas_id", "kelas"],
//      scale: 20,
//      geometries: true
//    });
//    Export.table.toDrive({collection: samples, description: "sampel_jatim", fileFormat: "CSV"});
// ============================================================================