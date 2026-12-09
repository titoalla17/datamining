# Deployment Model Prediksi Intensi Pembelian Pengunjung E-Commerce
Kelompok 3 – Praktikum Penambangan Data

Model final: **Random Forest** (n_estimators=700, max_depth=8, min_samples_leaf=2, max_features=0.3) dengan **threshold 0.354**.
Hasil pada data uji (2.441 sesi): ROC-AUC 0.9361, PR-AUC 0.7596, Precision 0.6494, Recall 0.7225, F1 0.6840
(TN 1910, FP 149, FN 106, TP 276), sama dengan hasil di notebook/PPT.

Proyek ini berisi:
- **Flask** (Session 13): form HTML → prediksi → halaman hasil, endpoint JSON `/api/predict`,
  dan **dashboard deteksi live** `/live` yang menerima sesi belanja nyata dari Shopee/Tokopedia.
- **Streamlit** (Session 14): prediksi satu sesi, **deteksi live e-commerce**, prediksi batch dari CSV,
  serta dashboard EDA & performa model.
- **Ekstensi browser** (Chrome/Edge): merekam sesi penjelajahan kita sendiri di shopee.co.id dan
  tokopedia.com, lalu mengirimnya ke Flask untuk diprediksi secara langsung.

## Struktur folder
```
purchase-intention-app/
├── online_shoppers_intention.csv   # dataset UCI
├── train_model.py                  # melatih & menyimpan model (joblib), opsi --with-live
├── live_tracker.py                 # sesi Shopee/Tokopedia -> 17 fitur dataset -> prediksi
├── model/
│   ├── rf_purchase_model.joblib    # pipeline: preprocessing + Random Forest
│   └── model_info.json             # threshold, metrik uji, opsi kategori, feature importance
├── flask_app/
│   ├── app.py                      # back end Flask + API live
│   ├── templates/index.html        # form input manual
│   ├── templates/result.html       # halaman hasil
│   ├── templates/live.html         # dashboard deteksi live
│   └── static/style.css
├── browser_extension/              # ekstensi Chrome/Edge (Manifest V3)
│   ├── manifest.json
│   ├── background.js               # menyusun sesi & mengirim ke Flask
│   ├── content.js                  # merekam halaman, durasi, klik keranjang + kotak prediksi
│   └── popup.html / popup.js       # status, akhiri sesi, pengaturan server
├── data/                           # dibuat otomatis saat ada sesi live
│   ├── live_sessions.json          # sesi live terbaru + prediksinya
│   ├── live_sessions.csv           # sesi selesai berlabel (format kolom = dataset)
│   └── page_stats.json             # statistik BounceRates/ExitRates/PageValues hasil belajar
├── streamlit_app.py                # dashboard Streamlit
└── requirements.txt
```

## 1. Instalasi
Buka Anaconda Prompt / terminal di folder `purchase-intention-app`:
```
pip install -r requirements.txt
```
> Model disimpan dengan scikit-learn 1.9.1. Jika versi scikit-learn kalian berbeda dan muncul error/peringatan saat load model,
> cukup latih ulang: `python train_model.py` (±15 detik). Hasilnya tetap sama karena `random_state=42`.

## 2. Deteksi live dari Shopee / Tokopedia (fitur utama)

### Langkah 1: jalankan server Flask
```
cd flask_app
python app.py
```
Biarkan jendela terminal ini tetap terbuka. Server berjalan di http://127.0.0.1:5000.

### Langkah 2: pasang ekstensi browser (sekali saja)
1. Buka `chrome://extensions` (Google Chrome) atau `edge://extensions` (Microsoft Edge).
2. Aktifkan **Developer mode** (pojok kanan atas di Chrome, panel kiri di Edge).
3. Klik **Load unpacked** lalu pilih folder `purchase-intention-app/browser_extension`.
4. (Opsional) Klik ikon puzzle di toolbar, lalu *pin* "Purchase Intention Live Tracker".

### Langkah 3: belanja seperti biasa
1. Buka https://shopee.co.id atau https://www.tokopedia.com, lalu cari barang, buka beberapa produk,
   klik **Masukkan Keranjang / Beli Sekarang** (Shopee) atau **+ Keranjang / Beli Langsung** (Tokopedia),
   dan buka keranjang. Kalian **tidak perlu benar-benar membayar**.
2. Di pojok kiri bawah halaman muncul kotak kecil berisi prediksi **MEMBELI / TIDAK MEMBELI** dan probabilitasnya.
   Kotak itu diperbarui setiap pindah halaman dan setiap ±10 detik. Klik kotak untuk mengecilkannya.
3. Buka http://127.0.0.1:5000/live (atau tombol **Buka dashboard live** di popup ekstensi) untuk melihat
   detail: 17 fitur yang dikirim ke model, daftar halaman beserta kategorinya, dan alasan prediksi.
4. Selesai belanja? Klik ikon ekstensi lalu **Akhiri sesi & simpan**. Sesi juga otomatis berakhir
   setelah 30 menit tidak aktif, sama seperti definisi sesi Google Analytics.

Contoh perubahan prediksi dalam satu sesi:

| Langkah | Halaman | Probabilitas | Prediksi |
|---|---|---|---|
| 1 | Beranda | ±5% | Tidak Membeli |
| 2–3 | Pencarian, detail produk | ±4–6% | Tidak Membeli |
| 4 | Detail produk + klik "Masukkan Keranjang" | ±75% | Membeli |
| 5 | Keranjang | ±78% | Membeli |

### Tanpa ekstensi: simulasi dari daftar URL
Di http://127.0.0.1:5000/live (bagian **Simulasi tanpa ekstensi**) atau di menu Streamlit
**Deteksi Live E-Commerce**, tempel URL Shopee/Tokopedia satu per baris dengan format `URL [detik] [keranjang]`:
```
https://shopee.co.id/ 15
https://shopee.co.id/search?keyword=sepatu%20lari 40
https://shopee.co.id/Sepatu-Lari-Pria-i.12345678.1111111 90
https://shopee.co.id/Sepatu-Lari-Pria-Ringan-i.12345678.2222222 120 keranjang
https://shopee.co.id/cart 35
```
Atau lewat API:
```
curl -X POST http://127.0.0.1:5000/api/live/simulate -H "Content-Type: application/json" ^
  -d "{\"urls\": \"https://www.tokopedia.com/ 10\nhttps://www.tokopedia.com/cart 30\"}"
```

### Bagaimana sesi nyata diubah menjadi 17 fitur dataset?
| Fitur | Cara dihitung dari sesi live |
|---|---|
| Administrative, Informational, ProductRelated (+ `_Duration`) | Setiap URL diklasifikasikan: beranda/pencarian/kategori/toko/produk/promo → **ProductRelated**; keranjang/checkout/pembayaran/akun/login/pesanan → **Administrative**; bantuan/kebijakan/blog → **Informational**. Durasi = detik halaman **aktif terlihat** di layar (maks. 30 menit per halaman). |
| BounceRates, ExitRates | Statistik GA per jenis halaman (bounce = sesi 1 halaman, exit = halaman terakhir sesi), dihitung dari sesi live yang sudah selesai dan dirata-rata untuk halaman dalam sesi. Selama data masih sedikit, nilai dicampur dengan nilai awal (prior). |
| PageValues | Seperti GA: nilai halaman = (sesi bertransaksi yang membuka halaman itu × 250) / sesi yang membuka halaman itu, dirata-rata untuk semua halaman dalam sesi. Nilai awal: keranjang 100, checkout 200, pembayaran 225, klik tombol keranjang/beli 100, halaman jelajah 0. |
| SpecialDay | Kedekatan dengan hari belanja besar Indonesia (tanggal kembar 1.1–12.12, Harbolnas, Lebaran, Valentine, Hari Ibu), dengan pola nilai 0–1 seperti dataset. |
| Month, Weekend | Dari tanggal sesi dimulai. |
| VisitorType | `New_Visitor` untuk sesi pertama di situs tersebut, `Returning_Visitor` setelahnya (diingat ekstensi). |
| OperatingSystems, Browser | Dari User-Agent. Kode dataset dianonimkan, jadi **pemetaannya asumsi**: Windows→2, Android→1, iOS→3, macOS→4; Chrome→2, Safari→1, Firefox→4, Edge→5, Opera→6. |
| TrafficType | Dari referrer halaman pertama (asumsi): langsung→1, mesin pencari→2, media sosial→3, situs lain→4, iklan (gclid/utm cpc)→13. |
| Region | Tidak diketahui artinya di dataset, jadi memakai kode paling umum (1). |

Sesi dianggap **bertransaksi** (Revenue = True) jika sampai di halaman pembayaran berhasil / terima kasih.

### Model ikut "belajar" dari sesi nyata
Setiap sesi yang selesai:
1. memperbarui statistik halaman di `data/page_stats.json`. Contohnya, produk yang pernah dibeli akan bernilai
   (PageValues > 0) saat dibuka lagi pada sesi berikutnya, dan BounceRates/ExitRates mengikuti perilaku nyata;
2. disimpan ke `data/live_sessions.csv` dengan kolom yang sama seperti dataset dan label `Revenue`.

Untuk melatih ulang Random Forest dengan dataset UCI **ditambah** sesi live berlabel:
```
python train_model.py --with-live
```
Sesi live hanya ditambahkan ke data **training**, sehingga metrik data uji tetap sebanding dengan hasil notebook.
Restart `python app.py` setelahnya agar model baru dipakai. Untuk kembali ke model asli: `python train_model.py`.

### Batasan yang perlu disampaikan saat presentasi
- Model dilatih dengan data GA sebuah toko online (UCI), bukan data Shopee/Tokopedia, jadi fitur live adalah
  **pendekatan** dari definisi aslinya. Probabilitas sebaiknya dibaca sebagai perbandingan antar-sesi, bukan angka pasti.
- Data pengunjung lain di Shopee/Tokopedia hanya dimiliki pemilik platform. Yang direkam di sini adalah sesi
  **browser kita sendiri**, dan semua data hanya disimpan di komputer lokal (`data/`).
- Pola URL Shopee/Tokopedia bisa berubah sewaktu-waktu. Aturan klasifikasinya ada di fungsi
  `_classify_shopee` / `_classify_tokopedia` pada `live_tracker.py`.

## 3. Prediksi manual dengan Flask
```
cd flask_app
python app.py
```
Buka http://127.0.0.1:5000. Tombol "Isi contoh" mengisi form dengan sesi nyata dari dataset untuk demo.
Menu di bagian atas halaman berpindah antara **Prediksi manual** dan **Deteksi live Shopee/Tokopedia**.

Contoh memanggil API:
```
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" ^
  -d "{\"PageValues\": 40, \"ProductRelated\": 18, \"ExitRates\": 0.025, \"Month\": \"Nov\"}"
```
(Fitur yang tidak dikirim diisi nilai default.)

Daftar endpoint:

| Endpoint | Fungsi |
|---|---|
| `GET /` | Form prediksi manual |
| `POST /api/predict` | Prediksi dari 17 fitur (JSON) |
| `GET /live` | Dashboard deteksi live |
| `POST /api/live/track` | Dipakai ekstensi: kirim sesi, terima prediksi |
| `POST /api/live/end` | Akhiri sesi (`{"session_id": "..."}`) |
| `GET /api/live/sessions` | Daftar sesi live terbaru |
| `POST /api/live/simulate` | Prediksi dari daftar URL (tidak disimpan) |
| `GET /api/live/summary` | Jumlah sesi berlabel & statistik halaman |
| `GET /api/live/export.csv` | Unduh `live_sessions.csv` |

## 4. Menjalankan versi Streamlit
Dari folder `purchase-intention-app`:
```
streamlit run streamlit_app.py
```
Buka http://localhost:8501. Menu di sidebar:
1. **Prediksi Satu Sesi**: isi form, klik Prediksi.
2. **Deteksi Live E-Commerce**: menampilkan sesi Shopee/Tokopedia yang direkam ekstensi (diperbarui tiap 3 detik)
   dan simulasi dari daftar URL. Untuk sesi live, server Flask (langkah 2) harus tetap berjalan karena Flask
   yang menerima data dari ekstensi.
3. **Prediksi Batch (CSV)**: unggah CSV (misalnya dataset ini atau `data/live_sessions.csv`), lihat dan unduh hasil prediksi.
4. **Dashboard Data & Model**: metrik uji, confusion matrix, feature importance, distribusi kelas, conversion per bulan.

## 5. (Opsional) Online-kan aplikasi Streamlit gratis
1. Upload seluruh folder ini ke repository GitHub.
2. Buka https://share.streamlit.io → **New app** → pilih repo, branch, dan file `streamlit_app.py`.
3. Klik **Deploy**. Aplikasi mendapat link publik yang bisa dibuka dari HP maupun laptop.

> Versi online hanya mendukung prediksi manual, batch, dashboard, dan simulasi URL. Perekaman live tetap
> membutuhkan Flask yang berjalan di komputer yang sama dengan browser (atau ubah alamat server di popup ekstensi).

## Catatan preprocessing (harus sama dengan saat training)
- Duplikat dihapus (12.330 → 12.205 baris), split stratified 80:20 (`random_state=42`).
- Fitur numerik (10) di-`StandardScaler`, fitur nominal (7: Month, VisitorType, Weekend, OperatingSystems, Browser, Region, TrafficType)
  di-`OneHotEncoder(handle_unknown="ignore")`. Kode angka seperti Browser diperlakukan sebagai kategori (string).
- Semua langkah ini ada di dalam satu `Pipeline`, jadi aplikasi cukup mengirim data mentah ke `model.predict_proba`.
- Label "Membeli" jika probabilitas ≥ 0.354.
