"""Gabungkan file dataset Kaggle (xlsx/csv) jadi satu CSV untuk train.py.

    pip install kagglehub openpyxl
    python prepare_kaggle.py                  # download via kagglehub, pakai subfolder Cleaned
    python prepare_kaggle.py <folder> [Cleaned|RAW|Summarized]

Label diambil dari kolom label jika ada; jika tidak ada, ditebak dari nama file
(mengandung 'hoax'/'hoaks'/'turnback' = hoaks, selain itu = fakta).
CEK ringkasan yang dicetak: jumlah baris dan label per file harus masuk akal.
"""
import sys
from pathlib import Path

import pandas as pd

from train import FACT_WORDS, HOAX_WORDS, LABEL_COLS, TEXT_COLS, TITLE_COLS, find_col


def read_any(f):
    if f.suffix.lower() == ".csv":
        df = pd.read_csv(f, encoding_errors="replace")
        return df if df.shape[1] > 1 else pd.read_csv(
            f, sep=";", encoding_errors="replace")
    return pd.read_excel(f, engine="openpyxl")


def longest_text_col(df, skip=None):
    cols = [
        c for c in df.columns if c != skip and (
            pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object)
    ]
    return max(cols,
               key=lambda c: df[c].astype(str).str.len().mean(),
               default=None)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else None
    subset = sys.argv[2] if len(sys.argv) > 2 else "Cleaned"
    if folder is None:
        import kagglehub
        folder = kagglehub.dataset_download(
            "linkgish/indonesian-fact-and-hoax-political-news")
    root = Path(folder)
    if (root / subset).is_dir():
        root = root / subset
    print(f"Folder dataset: {root}")

    files = sorted(p for p in root.rglob("*")
                   if p.suffix.lower() in (".xlsx", ".csv"))
    parts = []
    for f in files:
        print(f"Membaca {f.name} ... (xlsx bisa makan waktu 1-2 menit)",
              flush=True)
        df = read_any(f)
        print(f"   kolom: {list(df.columns)}")
        ttl, y = find_col(df, None, TITLE_COLS), find_col(df, None, LABEL_COLS)
        t = find_col(df, None, TEXT_COLS) or longest_text_col(df, skip=ttl)
        if t is None:
            print("   LEWATI: kolom teks tidak ditemukan")
            continue
        s = y and df[y].astype(str).str.strip().str.lower()
        if y and set(s) <= HOAX_WORDS | FACT_WORDS:
            lab, how = s.isin(HOAX_WORDS), f"kolom '{y}'"
        else:
            is_hoax = any(k in f.name.lower()
                          for k in ("hoax", "hoaks", "turnback"))
            lab, how = pd.Series(is_hoax, index=df.index), "nama file"
        parts.append(
            pd.DataFrame({
                "title": df[ttl].fillna("") if ttl else "",
                "text": df[t].fillna("").astype(str),
                "label": lab.map({
                    True: "hoax",
                    False: "fakta"
                }),
                "source": f.name
            }))
        print(
            f"   {len(df)} baris | teks dari '{t}' | judul dari '{ttl}' | label dari {how}"
        )

    if not parts:
        raise SystemExit("Tidak ada file yang bisa dipakai.")
    out = pd.concat(parts, ignore_index=True)
    out = out[out.text.str.len() > 0]
    Path("data").mkdir(exist_ok=True)
    out.to_csv("data/dataset_kaggle.csv", index=False)
    print("\nRingkasan:\n" +
          out.groupby(["source", "label"]).size().to_string())
    print("\nTersimpan: data/dataset_kaggle.csv")
    print(
        "Lanjut: python train.py --data data/dataset_kaggle.csv --max-per-class 5000"
    )


if __name__ == "__main__":
    main()
