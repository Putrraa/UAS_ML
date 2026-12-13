"""Aplikasi web Flask: deteksi berita hoaks berbahasa Indonesia."""
import math
import re
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

from preprocess import preprocess

app = Flask(__name__)
MODEL_PATH = Path(__file__).parent / "models" / "hoax_model.joblib"
_bundle = None


def bundle():
    global _bundle
    if _bundle is None and MODEL_PATH.exists():
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def hoax_score(model, X):
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(X)[0, 1])
    return 1 / (1 + math.exp(-float(model.decision_function(X)[0]))
                )  # SVM: perkiraan skor


def analyze(text):
    b = bundle()
    if b is None:
        return {
            "error":
            "Model belum ada. Jalankan: python train.py --data data/dataset.csv"
        }
    clean = preprocess(text)
    if b.get("max_words"):
        clean = " ".join(clean.split()[:b["max_words"]])
    if len(clean.split()) < 3:
        return {
            "error":
            "Teks terlalu pendek. Tempel paragraf berita yang lebih lengkap."
        }
    vec, model, w = b["vectorizer"], b["model"], b["weights"]
    score = hoax_score(model, vec.transform([clean]))

    # Kata pemicu: bobot TF-IDF x koefisien model, per kata pada teks asli
    segs = []
    for part in re.findall(r"\w+|\W+", text):
        s = 0.0
        if re.match(r"\w", part):
            i = vec.vocabulary_.get(preprocess(part))
            if i is not None:
                s = float(w[i] * vec.idf_[i])
        segs.append([part, s])
    peak = max((abs(s) for _, s in segs), default=0) or 1
    segs = [{
        "t": t,
        "s": round(s / peak, 2) if abs(s / peak) >= 0.15 else 0
    } for t, s in segs]
    is_hoax = score >= 0.5
    return {
        "is_hoax": is_hoax,
        "verdict":
        "Terindikasi hoaks" if is_hoax else "Cenderung berita fakta",
        "score": round(score * 100, 1),
        "model": b["model_name"],
        "segments": segs,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    text = request.form.get("text",
                            "").strip() if request.method == "POST" else ""
    result = analyze(text) if text else None
    return render_template("index.html", text=text, result=result)


@app.post("/api/predict")
def api_predict():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify(error="Field 'text' wajib diisi."), 400
    r = analyze(text)
    r.pop("segments", None)
    return jsonify(r), (400 if "error" in r else 200)


if __name__ == "__main__":
    app.run(debug=True)
