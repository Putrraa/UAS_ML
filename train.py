"""Training + evaluasi model deteksi hoaks.

Contoh:
    python train.py --data data/dataset.csv
    python train.py --data data/dataset.csv --text-col content --label-col label --hoax-label 1
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from preprocess import preprocess

TEXT_COLS = [
    "tweet", "text", "content", "isi", "article", "artikel", "berita", "body",
    "narasi", "clean_text"
]
TITLE_COLS = ["title", "judul", "headline"]
LABEL_COLS = [
    "label", "class", "kelas", "hoax", "is_hoax", "target", "category"
]
HOAX_WORDS = {
    "hoax", "hoaks", "fake", "false", "salah", "disinformasi", "misinformasi",
    "1"
}
FACT_WORDS = {
    "fakta", "fact", "real", "true", "valid", "benar", "asli", "non-hoax",
    "nonhoax", "non-hoaks", "0"
}

NEW_TEXTS = [  # pengujian teks baru
    "Beredar pesan berantai: minum air rebusan daun ini sembuhkan semua penyakit dalam sehari, share ke semua grup!",
    "Pemerintah menetapkan anggaran pendidikan dalam rapat paripurna DPR yang dihadiri sejumlah menteri.",
    "Viral video bantuan tunai Rp10 juta untuk semua warga, klik link ini dan isi data pribadi Anda sekarang.",
    "Badan Meteorologi memprakirakan hujan dengan intensitas sedang di sebagian wilayah Jawa Timur pekan ini.",
]


def find_col(df, given, candidates):
    if given:
        if given not in df.columns:
            raise SystemExit(
                f"Kolom '{given}' tidak ada. Kolom tersedia: {list(df.columns)}"
            )
        return given
    lower = {c.lower(): c for c in df.columns}
    return next((lower[c] for c in candidates if c in lower), None)


def to_binary(series, hoax_label):
    s = series.astype(str).str.strip().str.lower()
    if hoax_label is not None:
        return (s == str(hoax_label).strip().lower()).astype(int)
    unknown = set(s.unique()) - HOAX_WORDS - FACT_WORDS
    if unknown:
        raise SystemExit(
            f"Nilai label tidak dikenali: {sorted(unknown)[:10]}. "
            f"Pakai --hoax-label <nilai yang berarti hoaks>.")
    return s.isin(HOAX_WORDS).astype(int)


def load(args):
    df = pd.read_csv(args.data, encoding_errors="replace")
    if df.shape[1] == 1:
        df = pd.read_csv(args.data, sep=";", encoding_errors="replace")
    tcol = find_col(df, args.text_col, TEXT_COLS)
    ycol = find_col(df, args.label_col, LABEL_COLS)
    ttl = find_col(df, args.title_col, TITLE_COLS)
    if tcol is None or ycol is None:
        raise SystemExit(
            f"Kolom teks/label tidak terdeteksi. Kolom: {list(df.columns)}. "
            f"Gunakan --text-col dan --label-col.")
    print(f"Kolom teks: {tcol} | judul: {ttl} | label: {ycol}")
    print("Distribusi label asli:\n", df[ycol].value_counts().to_string())
    text = df[tcol].fillna("").astype(str)
    if ttl and ttl != tcol:
        text = df[ttl].fillna("").astype(str) + ". " + text
    out = pd.DataFrame({
        "text": text,
        "y": to_binary(df[ycol], args.hoax_label)
    })
    out = out[out.text.str.len() > 0].drop_duplicates("text")
    print(
        f"Mapping label -> 1 = hoaks, 0 = fakta. Hoaks: {out.y.sum()}, Fakta: {(out.y == 0).sum()}"
    )
    if args.max_per_class:
        out = pd.concat([
            g.sample(min(len(g), args.max_per_class), random_state=args.seed)
            for _, g in out.groupby("y")
        ])
    return out


def explain_weights(model):
    if isinstance(model, MultinomialNB):
        return model.feature_log_prob_[1] - model.feature_log_prob_[0]
    return model.coef_[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--text-col"), ap.add_argument(
        "--title-col"), ap.add_argument("--label-col")
    ap.add_argument("--hoax-label",
                    help="nilai pada kolom label yang berarti hoaks")
    ap.add_argument("--max-per-class",
                    type=int,
                    default=0,
                    help="batasi data per kelas (0 = semua)")
    ap.add_argument(
        "--max-words",
        type=int,
        default=0,
        help=
        "potong teks ke N kata pertama (setelah preprocessing) agar panjang antar kelas setara"
    )
    ap.add_argument(
        "--match-length",
        action="store_true",
        help=
        "potong tiap teks fakta ke panjang acak yang diambil dari sebaran panjang hoaks"
    )
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = load(args)
    print("Preprocessing...")
    data["clean"] = data.text.map(preprocess)
    data = data[data.clean.str.split().str.len() >= 3]

    n = data.clean.str.split().str.len()
    print(
        "\nPanjang teks (kata setelah preprocessing) per kelas, 0 = fakta, 1 = hoaks:"
    )
    print(
        n.groupby(data.y).describe()[["mean", "50%",
                                      "max"]].round(0).to_string())

    def trunc(t):
        return " ".join(t.split()[:args.max_words]) if args.max_words else t

    data["clean"] = data.clean.map(trunc)

    if args.match_length:  # samakan sebaran panjang teks fakta dengan hoaks
        rng = np.random.default_rng(args.seed)
        fact = (data.y == 0).to_numpy()
        clean = data.clean.to_numpy(dtype=object)
        lengths = np.array([len(t.split()) for t in clean[~fact]])
        targets = rng.choice(lengths, size=int(fact.sum()))
        clean[fact] = [
            " ".join(t.split()[:k]) for t, k in zip(clean[fact], targets)
        ]
        data["clean"] = clean
        n2 = data.clean.str.split().str.len()
        print("\nSetelah penyamaan panjang (kata) per kelas:")
        print(
            n2.groupby(data.y).describe()[["mean", "50%",
                                           "max"]].round(0).to_string())

    X_tr, X_te, y_tr, y_te = train_test_split(data.clean,
                                              data.y,
                                              test_size=args.test_size,
                                              stratify=data.y,
                                              random_state=args.seed)
    print(f"Train: {len(X_tr)} | Test: {len(X_te)}")

    vec = TfidfVectorizer(ngram_range=(1, 2),
                          min_df=2,
                          max_df=0.9,
                          max_features=50000,
                          sublinear_tf=True)
    Xtr, Xte = vec.fit_transform(X_tr), vec.transform(X_te)

    models = {
        "Naive Bayes":
        MultinomialNB(alpha=0.1),
        "Logistic Regression":
        LogisticRegression(max_iter=1000, C=3.0, class_weight="balanced"),
        "Linear SVM":
        LinearSVC(C=1.0, class_weight="balanced"),
    }
    rows, fitted = [], {}
    Path("reports").mkdir(exist_ok=True), Path("models").mkdir(exist_ok=True)
    for name, m in models.items():
        m.fit(Xtr, y_tr)
        pred = m.predict(Xte)
        p, r, f, _ = precision_recall_fscore_support(y_te,
                                                     pred,
                                                     pos_label=1,
                                                     average="binary")
        rows.append({
            "model":
            name,
            "accuracy":
            accuracy_score(y_te, pred),
            "precision_hoaks":
            p,
            "recall_hoaks":
            r,
            "f1_hoaks":
            f,
            "f1_macro":
            precision_recall_fscore_support(y_te, pred, average="macro")[2]
        })
        fitted[name] = (m, pred)
        print(f"\n=== {name} ===\n" + classification_report(
            y_te, pred, target_names=["fakta", "hoaks"], digits=4))

    res = pd.DataFrame(rows).round(4)
    res.to_csv("reports/model_comparison.csv", index=False)
    print("\nPerbandingan model:\n", res.to_string(index=False))

    best = res.sort_values("f1_macro", ascending=False).iloc[0]["model"]
    model, pred = fitted[best]
    print(
        f"\nModel terbaik (macro-F1, adil untuk data tidak seimbang): {best}")

    cm = confusion_matrix(y_te, pred)
    ConfusionMatrixDisplay(cm,
                           display_labels=["fakta",
                                           "hoaks"]).plot(cmap="Blues",
                                                          values_format="d")
    plt.title(f"Confusion Matrix - {best}"), plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=150), plt.close()
    Path("reports/classification_report.txt").write_text(
        classification_report(y_te,
                              pred,
                              target_names=["fakta", "hoaks"],
                              digits=4))
    test = data.loc[X_te.index,
                    ["text", "clean", "y"]].copy()  # dipakai gemini_eval.py
    test["svm_pred"] = pred
    test.to_csv("reports/test_set.csv", index=False)

    w = explain_weights(model)
    terms = np.array(vec.get_feature_names_out())
    order = np.argsort(w)
    pd.DataFrame({"kata_hoaks": terms[order[::-1][:30]], "kata_fakta": terms[order[:30]]}) \
        .to_csv("reports/top_words.csv", index=False)

    metrics = res[res.model == best].iloc[0].to_dict()
    metrics.update(n_train=int(len(X_tr)), n_test=int(len(X_te)))
    Path("reports/metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str))
    joblib.dump(
        {
            "vectorizer": vec,
            "model": model,
            "weights": w,
            "model_name": best,
            "max_words": args.max_words,
            "metrics": metrics
        },
        "models/hoax_model.joblib",
        compress=3)

    print("\nPengujian teks baru:")
    for t in NEW_TEXTS:
        x = vec.transform([trunc(preprocess(t))])
        s = model.predict_proba(x)[0, 1] if hasattr(
            model, "predict_proba") else float(model.decision_function(x)[0])
        print(
            f"  [{'HOAKS' if model.predict(x)[0] else 'FAKTA'}] skor={s:.3f} | {t[:80]}"
        )
    print(
        "\nModel tersimpan di models/hoax_model.joblib, laporan di folder reports/"
    )


if __name__ == "__main__":
    main()
