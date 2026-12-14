"""Bandingkan 3 variasi prompt Gemini dengan SVM pada sampel data uji yang SAMA.

Prasyarat: jalankan train.py dulu (menghasilkan reports/test_set.csv), lalu:
    export GEMINI_API_KEY="..."     # kunci dari Google AI Studio
    export GEMINI_MODEL="..."       # ID model free tier yang tampil di akunmu
    python gemini_eval.py --n 60 --delay 4

Hasil panggilan disimpan di reports/gemini_raw.csv sehingga bisa dilanjutkan jika terhenti (tidak memboroskan kuota).
"""
import argparse
import csv
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from gemini_client import PROMPT_NAMES, GeminiError, classify
from preprocess import raw_prefix

RAW = Path("reports/gemini_raw.csv")


def score(name, y, pred):
    pred = [1 - t if p is None else p for t, p in zip(y, pred)]  # jawaban tak terbaca dihitung salah
    p, r, f, _ = precision_recall_fscore_support(y, pred, pos_label=1, average="binary", zero_division=0)
    return {"metode": name, "n": len(y), "accuracy": accuracy_score(y, pred), "precision_hoaks": p,
            "recall_hoaks": r, "f1_hoaks": f, "f1_macro": f1_score(y, pred, average="macro")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="jumlah sampel (dibagi rata hoaks/fakta)")
    ap.add_argument("--delay", type=float, default=4.0, help="jeda antar panggilan (detik)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", help="ID model (default: env GEMINI_MODEL)")
    args = ap.parse_args()

    test = pd.read_csv("reports/test_set.csv")
    half = args.n // 2
    sample = pd.concat([g.sample(min(len(g), half), random_state=args.seed) for _, g in test.groupby("y")])
    sample = sample.reset_index(drop=False).rename(columns={"index": "idx"})
    sample["llm_text"] = [raw_prefix(t, max(len(c.split()), 1)) for t, c in zip(sample.text, sample.clean)]
    print(f"Sampel: {len(sample)} teks ({int(sample.y.sum())} hoaks, {int((sample.y == 0).sum())} fakta)")

    cache = {}
    if RAW.exists():
        for row in csv.DictReader(RAW.open(encoding="utf-8")):
            cache[(int(row["idx"]), int(row["pid"]))] = row["label"] or None
    new_file = not RAW.exists()
    f = RAW.open("a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new_file:
        w.writerow(["idx", "pid", "label", "output"])

    errors = 0
    for pid in (1, 2, 3):
        for _, row in sample.iterrows():
            key = (int(row.idx), pid)
            if key in cache:
                continue
            try:
                label, out = classify(row.llm_text, pid, model=args.model)
                errors = 0
            except GeminiError as e:
                errors += 1
                print(f"  gagal (prompt {pid}, idx {row.idx}): {e}")
                if errors >= 3:
                    raise SystemExit("3 kegagalan beruntun, dihentikan. Cek kunci/model/kuota lalu jalankan ulang (hasil sebelumnya tersimpan).")
                continue
            cache[key] = label
            w.writerow([row.idx, pid, label or "", out.replace("\n", " ")[:500]]); f.flush()
            time.sleep(args.delay)
        print(f"Selesai {PROMPT_NAMES[pid]}")
    f.close()

    y = sample.y.tolist()
    rows = [score("SVM (model sendiri)", y, sample.svm_pred.tolist())]
    for pid in (1, 2, 3):
        preds = [None if cache.get((int(i), pid)) is None else int(cache[(int(i), pid)] == "hoax") for i in sample.idx]
        r = score(f"Gemini - {PROMPT_NAMES[pid]}", y, preds)
        r["tak_terbaca"] = sum(p is None for p in preds)
        rows.append(r)
    res = pd.DataFrame(rows).round(4)
    res.to_csv("reports/gemini_comparison.csv", index=False)
    print("\nPerbandingan pada sampel yang sama:\n" + res.to_string(index=False))

    detail = sample[["idx", "y", "svm_pred"]].copy()
    detail["cuplikan"] = sample.llm_text.str[:160]
    for pid in (1, 2, 3):
        detail[f"p{pid}"] = [cache.get((int(i), pid)) for i in sample.idx]
    detail.to_csv("reports/gemini_details.csv", index=False)
    print("\nDetail per teks: reports/gemini_details.csv | tabel: reports/gemini_comparison.csv")


if __name__ == "__main__":
    main()
