"""
Aplikasi Flask - Prediksi Intensi Pembelian Pengunjung E-Commerce
(mengikuti alur Session 13: load model -> form HTML -> prediksi -> halaman hasil)

Selain form manual, aplikasi ini menerima sesi penjelajahan NYATA dari
Shopee / Tokopedia yang direkam ekstensi browser (folder browser_extension/)
dan memprediksinya secara live di http://127.0.0.1:5000/live

Jalankan dari folder flask_app:
    python app.py
lalu buka http://127.0.0.1:5000
"""
import json
import os
import sys

import joblib
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
MODEL_DIR = os.path.join(ROOT_DIR, "model")
sys.path.insert(0, ROOT_DIR)

import live_tracker  # noqa: E402  (modul di folder utama proyek)

model = joblib.load(os.path.join(MODEL_DIR, "rf_purchase_model.joblib"))
with open(os.path.join(MODEL_DIR, "model_info.json")) as f:
    INFO = json.load(f)

THRESHOLD = INFO["threshold"]
NUMERIC = INFO["numeric_features"]
CATEGORICAL = INFO["categorical_features"]
OPTIONS = INFO["category_options"]

store = live_tracker.LiveStore(model, THRESHOLD)
predict_features = live_tracker.make_predictor(model)

app = Flask(__name__)


@app.after_request
def allow_extension(resp):
    """Izinkan ekstensi browser memanggil API dari halaman Shopee/Tokopedia."""
    if request.path.startswith("/api/"):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


def predict_one(data: dict):
    row = {}
    for c in NUMERIC:
        row[c] = float(data.get(c, 0) or 0)
    for c in CATEGORICAL:
        row[c] = str(data.get(c, OPTIONS[c][0]))
    X = pd.DataFrame([row])
    proba = float(model.predict_proba(X)[0, 1])
    label = int(proba >= THRESHOLD)
    return row, proba, label


@app.route("/")
def home():
    return render_template("index.html", options=OPTIONS, info=INFO)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        row, proba, label = predict_one(request.form.to_dict())
    except ValueError:
        return render_template("index.html", options=OPTIONS, info=INFO,
                               error="Pastikan semua isian numerik berupa angka."), 400
    return render_template("result.html", row=row, proba=proba, label=label,
                           threshold=THRESHOLD, info=INFO)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Endpoint JSON, contoh:
    curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
         -d '{"PageValues": 25, "ProductRelated": 40, "Month": "Nov", ...}'
    """
    data = request.get_json(force=True, silent=True) or {}
    try:
        _, proba, label = predict_one(data)
    except ValueError:
        return jsonify({"error": "Input numerik tidak valid"}), 400
    return jsonify({
        "probability_purchase": round(proba, 4),
        "threshold": THRESHOLD,
        "prediction": label,
        "prediction_label": "Membeli" if label else "Tidak Membeli",
    })


# ---------------------------------------------------------------- deteksi live
@app.route("/live")
def live():
    return render_template("live.html", info=INFO, threshold=THRESHOLD)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "threshold": THRESHOLD})


@app.route("/api/live/track", methods=["POST"])
def live_track():
    """Dipanggil ekstensi setiap kali pengguna membuka halaman baru / tiap ±10 detik."""
    payload = request.get_json(force=True, silent=True) or {}
    try:
        rec = store.track(payload)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(rec)


@app.route("/api/live/end", methods=["POST"])
def live_end():
    sid = (request.get_json(force=True, silent=True) or {}).get("session_id", "")
    rec = store.end(str(sid))
    return jsonify(rec or {"error": "sesi tidak ditemukan"}), 200 if rec else 404


@app.route("/api/live/sessions")
def live_sessions():
    limit = request.args.get("limit", 50, type=int)
    return jsonify(store.list(limit))


@app.route("/api/live/summary")
def live_summary():
    return jsonify(store.summary())


@app.route("/api/live/simulate", methods=["POST"])
def live_simulate():
    """Coba deteksi tanpa ekstensi: kirim daftar URL (satu per baris, opsional detik)."""
    data = request.get_json(force=True, silent=True) or {}
    pageviews = data.get("pageviews") or live_tracker.parse_url_list(data.get("urls", ""))
    if not pageviews:
        return jsonify({"error": "Masukkan minimal satu URL yang diawali http"}), 400
    session = {"pageviews": pageviews, "returning": bool(data.get("returning")),
               "referrer": data.get("referrer", ""),
               "user_agent": data.get("user_agent") or request.headers.get("User-Agent", "")}
    return jsonify(live_tracker.analyze(session, predict_features, THRESHOLD, store.stats))


@app.route("/api/live/export.csv")
def live_export():
    if not os.path.exists(live_tracker.EXPORT_CSV):
        return Response("Belum ada sesi yang selesai.\n", mimetype="text/plain", status=404)
    with open(live_tracker.EXPORT_CSV, encoding="utf-8") as f:
        return Response(f.read(), mimetype="text/csv", headers={
            "Content-Disposition": "attachment; filename=live_sessions.csv"})


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
