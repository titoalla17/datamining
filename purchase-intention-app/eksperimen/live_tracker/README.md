# Eksperimen: deteksi intensi dari penjelajahan live

Folder ini menyimpan eksperimen lama: ekstensi browser merekam sesi Shopee/Tokopedia, lalu `live_tracker.py`
mengubah rekaman itu menjadi 17 fitur dataset dan mengirimnya ke model Random Forest.

Aplikasi utama tidak lagi memakai eksperimen ini karena beberapa fitur tidak bisa dihitung setara dengan dataset:
- PageValues, BounceRates, dan ExitRates di dataset berasal dari Google Analytics ribuan pengunjung. Di sini
  nilainya berasal dari sedikit sesi rekaman sendiri ditambah nilai awal yang ditetapkan manual.
- OperatingSystems, Browser, TrafficType, dan Region di dataset berupa kode anonim, sehingga pemetaannya hanya asumsi.
- Shopee dan Tokopedia bukan website asal dataset.

Isi folder:
- `browser_extension/`, `live_tracker.py`, `data/`: kode dan data eksperimen
- `flask_app_live.py`, `streamlit_app_live.py`, `templates/live.html`: versi aplikasi yang memakai eksperimen
- `README_lama.md`: README proyek sebelum dirapikan

File-file ini disimpan sebagai arsip dan tidak lagi dirawat. Untuk menjalankannya, salin kembali ke folder
proyek sesuai struktur lama di `README_lama.md`.
