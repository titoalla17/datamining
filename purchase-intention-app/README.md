# Asisten Marketing E-Commerce
Kelompok 3, Praktikum Penambangan Data

Aplikasi ini membantu tim marketing toko online membaca satu sesi kunjungan: seberapa besar peluang
pengunjung membeli, pengunjung itu termasuk tipe apa, alasan model menilai begitu, dan aksi apa yang layak
diambil. Kami memakai dua algoritma machine learning yang dilatih dari dataset Online Shoppers Purchasing
Intention (UCI, 12.330 sesi):

| Jenis | Algoritma | Tugas di aplikasi |
|---|---|---|
| Supervised | Random Forest (700 pohon, max_depth 8, threshold 0,354) | Memprediksi peluang sesi berakhir dengan pembelian |
| Unsupervised | K-Means (k = 5) | Mengelompokkan sesi ke 5 persona perilaku |

Random Forest di sini sama persis dengan model final UTS: ROC-AUC 0,9361, PR-AUC 0,7596, recall 0,7225,
precision 0,6494 pada 2.441 sesi data uji.

## Fitur

Versi Streamlit (aplikasi utama) berbentuk dashboard dengan tujuh halaman:

| Halaman | Isi |
|---|---|
| Ringkasan | KPI utama (jumlah sesi, konversi, PR-AUC, ROC-AUC, recall), konversi & komposisi persona, konversi per bulan, fitur paling berpengaruh |
| Analisis Sesi | Isi data sesi, hasil langsung muncul: peluang membeli, persona, aksi yang disarankan, alasan prediksi per fitur, dan kurva "bagaimana jika" |
| Prediksi Batch | Unggah CSV, dapatkan peluang, persona, dan aksi untuk setiap baris, lalu unduh hasilnya |
| Simulasi Strategi | Masukkan biaya promo dan keuntungan per pembeli, aplikasi mencari ambang promo dengan profit terbesar pada data uji |
| Persona Pengunjung | Profil 5 persona hasil K-Means, tingkat konversinya, peta PCA, dan alasan memilih k = 5 |
| Uji dengan Data Test | Pilih sesi dari data uji, bandingkan tebakan model dengan label asli, termasuk kasus salah |
| Performa Model | Metrik, confusion matrix, kurva ROC dan Precision-Recall, feature importance, konversi per bulan |

Versi Flask menyediakan form analisis satu sesi dan REST API (`/api/predict`, `/api/personas`, `/api/health`)
untuk aplikasi lain.

## Persona hasil K-Means

| Persona | Porsi sesi | Konversi | Ciri utama |
|---|---|---|---|
| Langsung Pergi | 6,2% | 0,5% | Satu halaman lalu keluar |
| Lihat Sekilas | 37,4% | 3,6% | Belasan halaman produk, tanpa halaman akun |
| Cek Akun & Produk | 26,1% | 6,7% | Membuka halaman akun lalu melihat produk |
| Riset Mendalam | 17,4% | 22,8% | Puluhan halaman produk, membaca halaman informasi |
| Siap Checkout | 12,9% | 66,2% | Mengunjungi halaman yang biasanya mendahului transaksi |

K-Means tidak melihat label pembelian. Kami menghitung konversi setelah clustering selesai, dan perbedaannya
yang jauh (0,5% sampai 66%) menunjukkan persona ini bermakna untuk strategi marketing.

## Struktur folder
```
purchase-intention-app/
├── online_shoppers_intention.csv   dataset UCI
├── core.py                         logika bersama: prediksi, alasan, persona, rekomendasi
├── train_model.py                  melatih Random Forest + K-Means, menyimpan artefak
├── streamlit_app.py                aplikasi utama (Streamlit)
├── .streamlit/config.toml          tema warna Streamlit
├── flask_app/                      form + REST API (Flask)
│   ├── app.py
│   ├── templates/index.html, result.html
│   └── static/style.css
├── model/                          hasil training
│   ├── rf_purchase_model.joblib    Random Forest + preprocessing
│   ├── kmeans_persona.joblib       scaler + K-Means
│   ├── model_info.json             threshold, metrik, persona, kurva
│   ├── test_predictions.csv        prediksi 2.441 sesi data uji
│   └── persona_map.csv             titik PCA untuk peta persona
├── eksperimen/live_tracker/        eksperimen deteksi live (tidak dipakai aplikasi utama)
└── requirements.txt
```

## Menjalankan

Buka terminal di folder `purchase-intention-app`, lalu aktifkan virtual environment:
```
..\.venv\Scripts\activate
pip install -r requirements.txt
```

Folder `model/` sudah berisi model siap pakai. Kalau ingin melatih ulang (sekitar 30 detik, hasilnya sama
karena `random_state=42`):
```
python train_model.py
```

Streamlit:
```
streamlit run streamlit_app.py
```
Buka http://localhost:8501.

Flask:
```
cd flask_app
python app.py
```
Buka http://127.0.0.1:5000. Contoh memanggil API dari PowerShell:
```
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/predict -ContentType "application/json" `
  -Body '{"PageValues": 12.5, "ProductRelated": 30, "ExitRates": 0.02, "Month": "Nov"}'
```

## Membuat link publik (bisa dibuka dari HP)
1. Unggah folder `purchase-intention-app` ke repository GitHub.
2. Buka https://share.streamlit.io, pilih **Create app**, pilih repo dan file `streamlit_app.py`.
3. Klik **Deploy**.

## Cara kerja beberapa fitur

**Alasan prediksi.** Random Forest terdiri dari 700 pohon keputusan. Untuk satu sesi, kami menelusuri jalur
sesi itu di setiap pohon dan mencatat berapa peluang naik atau turun di setiap percabangan, lalu
menjumlahkannya per fitur (metode tree interpreter / Saabas). Peluang awal (15,6%) ditambah semua kontribusi
sama persis dengan probabilitas akhir model.

**Rekomendasi aksi.** Aplikasi menggabungkan persona dengan tingkat peluang (rendah < 15%, menengah 15% sampai
di bawah 0,354, tinggi di atas 0,354). Kami menulis 15 aturan ini sendiri berdasarkan profil tiap persona.
Aturan ini bukan hasil model.

**Simulasi strategi.** Profit = pembeli yang ditarget × keuntungan per pembeli − sesi yang ditarget × biaya
promo, dihitung untuk setiap ambang 0,02 sampai 0,98 pada data uji. Asumsinya sederhana: promo tidak mengubah
perilaku pengunjung. Kami memakainya untuk menunjukkan bahwa ambang terbaik bergantung pada biaya bisnis,
bukan hanya pada metrik model.

## Catatan preprocessing
- Duplikat dihapus (12.330 menjadi 12.205 baris), lalu split stratified 80:20 dengan `random_state=42`.
- Random Forest: 10 fitur numerik memakai `StandardScaler`, 7 fitur nominal memakai `OneHotEncoder`. Kode
  angka seperti Browser diperlakukan sebagai kategori.
- K-Means: 9 fitur perilaku, `log1p` untuk jumlah dan durasi halaman (distribusinya sangat miring), lalu
  `StandardScaler`. K-Means hanya dilatih pada data training.
