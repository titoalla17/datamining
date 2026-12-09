# IntentIQ
Kelompok 3, Praktikum Penambangan Data

IntentIQ membantu tim marketing toko online menilai sesi yang sudah tercatat, membandingkan pola
kunjungan, dan memprioritaskan audiens dari CSV. Dua model menggunakan dataset historis Online Shoppers
Purchasing Intention dari UCI (12.330 sesi sebelum deduplikasi).

| Jenis | Algoritma | Tugas di aplikasi |
|---|---|---|
| Supervised | Random Forest (700 pohon, max_depth 8, threshold 0,354) | Memprediksi peluang sesi berakhir dengan pembelian |
| Unsupervised | K-Means (k = 5) | Mengelompokkan sesi ke 5 persona perilaku |

Random Forest di sini sama persis dengan model final UTS: ROC-AUC 0,9361, PR-AUC 0,7596, recall 0,7225,
precision 0,6494 pada 2.441 sesi data uji.

## Fitur

Streamlit adalah aplikasi utama. Mulai dari contoh dataset atau unggah CSV dari Ringkasan.

| Bagian | Halaman | Tugas |
|---|---|---|
| Workspace | Ringkasan | Tinjau data historis dan konversi segmen, mulai analisis atau buka unggahan CSV. |
| Workspace | Analisis Pengunjung | Tinjau 17 nilai contoh atau masukkan semuanya sendiri. Klik Analisis sesi untuk melihat skor, segmen, aksi, kontribusi fitur dan sensitivitas. |
| Workspace | Bandingkan Sesi | Pilih atau edit dua profil, jalankan perbandingan, lalu unduh ringkasan. |
| Workspace | Analisis Audiens | Unduh contoh CSV, unggah file, jalankan analisis, urutkan atau filter sesi, lalu unduh hasil. |
| Strategi | Segmen Pengunjung | Bandingkan porsi dan konversi historis, buka profil perilaku, saran aksi, peta PCA dan evaluasi K-Means. |
| Strategi | Simulasi Kampanye | Bandingkan hasil simulasi pada berbagai ambang dengan memasukkan biaya dan keuntungan. |
| Model | Data Uji | Filter dan periksa contoh prediksi uji, pembelian yang tercatat, serta kontribusi fitur. |
| Model | Performa Model | Tinjau metrik, confusion matrix, kurva ROC dan Precision–Recall, serta feature importance. |

Nilai manual dimulai kosong. Analisis memakai data historis atau data yang Anda masukkan. Skor Random
Forest dan segmen K-Means tidak menunjukkan pembelian aktual untuk sesi baru. Lihat
[sistem desain](../DESIGN.md) dan [laporan redesign](docs/REDESIGN.md).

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

Tim menghitung porsi dan konversi pada data latih setelah menjalankan K-Means. Label segmen merangkum
pola perilaku sesi. Label tersebut tidak mengukur niat individu atau demografi.

## Struktur folder
```
purchase-intention-app/
├── online_shoppers_intention.csv   dataset UCI
├── core.py                         logika bersama: prediksi, alasan, persona, rekomendasi
├── train_model.py                  melatih Random Forest + K-Means, menyimpan artefak
├── streamlit_app.py                navigasi aplikasi utama
├── workspace_ui.py, workspace.css  komponen, format dan gaya bersama
├── session_ui.py, session_compare.py, audience_ui.py
├── strategy_views.py, model_views.py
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

## Menjalankan dan deployment

Dari **root repository** (Python 3.12):

```bash
python3.12 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r purchase-intention-app/requirements-dev.txt
python -m pip check
python purchase-intention-app/scripts/preflight.py
python -m pytest purchase-intention-app/tests -v
python -m streamlit run purchase-intention-app/streamlit_app.py
```

Streamlit: http://localhost:8501. Flask lokal (opsional):

```bash
python purchase-intention-app/flask_app/app.py
```

`POST /api/predict` sekarang mewajibkan seluruh 17 fitur yang valid. Untuk demonstrasi
saja, `POST /api/predict?example_defaults=1` mengizinkan nilai default dan mengembalikan
`defaulted_fields`. Lihat [panduan deployment](docs/DEPLOYMENT_QA.md) untuk request lengkap,
CI, cloud, verifikasi release, batas penggunaan, dan skenario demo. Artefak model UTS tidak
perlu dilatih ulang; hanya load joblib dari repository tim yang dipercaya.

Untuk deployment Community Cloud, pilih entrypoint `purchase-intention-app/streamlit_app.py`,
branch yang sudah direview, dan Python 3.12. Link publik hanya dibagikan setelah lulus gate
QA, pemeriksaan privasi, dan smoke test. Flask dev server tidak untuk hosting publik.

## Cara kerja beberapa fitur

**Alasan prediksi.** Random Forest terdiri dari 700 pohon keputusan. Untuk satu sesi, kami menelusuri jalur
sesi itu di setiap pohon dan mencatat berapa peluang naik atau turun di setiap percabangan, lalu
menjumlahkannya per fitur (metode tree interpreter / Saabas). Peluang awal (15,6%) ditambah semua kontribusi
sama persis dengan probabilitas akhir model.

**Rekomendasi aksi.** Aplikasi menggabungkan persona dengan tingkat skor. Skor rendah berada di bawah
15%, menengah mulai 15% hingga di bawah 35,4%, dan tinggi mulai 35,4%. Tim menetapkan 15 aturan
berdasarkan profil tiap persona.

**Simulasi strategi.** Profit = pembeli yang ditarget × keuntungan per pembeli − sesi yang ditarget × biaya
promo, dihitung untuk setiap ambang 0,02 sampai 0,98 pada data uji. Asumsinya sederhana: promo tidak mengubah
perilaku pengunjung. Hasil membandingkan skenario biaya dan keputusan penargetan pada data uji.

## Catatan preprocessing
- Duplikat dihapus (12.330 menjadi 12.205 baris), lalu split stratified 80:20 dengan `random_state=42`.
- Random Forest: 10 fitur numerik memakai `StandardScaler`, 7 fitur nominal memakai `OneHotEncoder`. Kode
  angka seperti Browser diperlakukan sebagai kategori.
- K-Means: 9 fitur perilaku, `log1p` untuk jumlah dan durasi halaman (distribusinya sangat miring), lalu
  `StandardScaler`. K-Means hanya dilatih pada data training.
