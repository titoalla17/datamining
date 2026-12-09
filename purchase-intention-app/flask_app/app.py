"""
Flask: form prediksi + REST API (materi Session 13).
Model dan logika sama dengan versi Streamlit (lihat core.py di folder proyek).

Jalankan dari folder flask_app:
    python app.py
Buka http://127.0.0.1:5000
"""
import os
import sys

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from core import DEFAULT_EXAMPLE, EXAMPLES, FEATURES, LABELS, Engine, fmt_value  # noqa: E402
from validation import InputValidationError  # noqa: E402

engine = Engine()
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024


@app.errorhandler(RequestEntityTooLarge)
def too_large(_error):
    return jsonify({"error": "Ukuran permintaan maksimum 1 MB."}), 413

# Warna persona: satu gradasi, terang = konversi rendah, gelap = konversi tinggi (sama dengan Streamlit)
RAMP = ["#c3d5e4", "#97b8d3", "#6b98bf", "#3f76a4", "#1d5583"]
PERSONA_COLOR = {p["name"]: c for p, c in
                 zip(sorted(engine.personas.values(), key=lambda p: p["conversion"]), RAMP)}

DEFAULT = EXAMPLES[DEFAULT_EXAMPLE]


def render_form(values=None, error=None, status=200):
    return render_template("index.html", v=values or DEFAULT, error=error, examples=EXAMPLES,
                           options=engine.options, info=engine.info), status


def result_payload(r, top=6):
    exp = r["explanation"]
    reasons = [{"feature": f, "label": LABELS[f], "value": fmt_value(f, v),
                "points": round(float(c) * 100, 2)}
               for f, c, v in zip(exp.feature, exp.contribution, exp.value)][:top]
    return {
        "probability_purchase": r["probability"],
        "threshold": engine.threshold,
        "prediction": r["label"],
        "prediction_label": "Membeli" if r["label"] else "Tidak membeli",
        "persona": {**{k: r["persona"][k] for k in ("name", "description", "conversion", "share")},
                    "color": PERSONA_COLOR[r["persona"]["name"]]},
        "recommended_action": r["action"],
        "base_rate": round(r["base_rate"], 4),
        "top_reasons": reasons,
    }


@app.route("/")
def home():
    name = request.args.get("contoh")
    return render_form(EXAMPLES.get(name))


@app.route("/predict", methods=["POST"])
def predict():
    form = {f: request.form.get(f, "").strip() for f in FEATURES}
    missing = [f for f in FEATURES if form.get(f, "") == ""]
    if missing:
        return render_form(form, "Isian berikut masih kosong: " + ", ".join(LABELS[m] for m in missing), 400)
    try:
        r = engine.analyze(form)
    except InputValidationError as exc:
        return render_form(form, str(exc), 400)
    data = result_payload(r)
    rows = [(LABELS[f], fmt_value(f, r["row"][f])) for f in FEATURES]
    scale = max(5.0, max(abs(x["points"]) for x in data["top_reasons"]))
    return render_template("result.html", d=data, rows=rows, scale=scale, info=engine.info)


# ------------------------------------------------------------------ REST API
@app.route("/api/health")
def api_health():
    return jsonify({"status": "ok", "threshold": engine.threshold, "features": FEATURES})


@app.route("/api/personas")
def api_personas():
    return jsonify(sorted(engine.personas.values(), key=lambda p: p["conversion"]))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Strict by default; explicit example_defaults=1 is for demonstration only."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "Body harus JSON object berisi fitur sesi."}), 400
    unknown = sorted(set(body) - set(FEATURES))
    if unknown:
        return jsonify({"error": "Fitur tidak dikenal: " + ", ".join(unknown)}), 400
    missing = [f for f in FEATURES if f not in body]
    use_example = request.args.get("example_defaults") == "1"
    if missing and not use_example:
        return jsonify({"error": "Fitur wajib belum lengkap: " + ", ".join(missing)}), 400
    data = {**DEFAULT, **body} if use_example else body
    try:
        result = engine.analyze(data)
    except InputValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    out = result_payload(result)
    if use_example:
        out["defaulted_fields"] = missing
        out["demo_mode"] = True
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=False)
