# Deteksi Berita Hoaks Berbahasa Indonesia dengan Klasifikasi Teks Berbasis Web Flask

UAS Kecerdasan Buatan 2026/2027 - Politeknik Negeri Malang PSDKU Kediri (D3 Manajemen Informatika)
Topik: **NLP (klasifikasi teks)** | Platform: **Aplikasi web (Flask)**

## 1. Dataset

- **Sumber:** Indonesian Fact and Hoax Political News (Kaggle) - https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news
- **Isi (subfolder `Cleaned`, format xlsx):** berita politik berbahasa Indonesia. Fakta dari CNN Indonesia (9.630), Kompas (4.723 terpakai), dan Tempo (6.592); hoaks dari TurnBackHoax (10.381, kolom `Narasi`). Label dari kolom `hoax`.
- **Setelah deduplikasi:** 20.945 fakta dan 10.371 hoaks. Untuk training dipakai sampel seimbang **5.000 per kelas** (9.977 data setelah filter minimal 3 kata): 7.981 latih dan 1.996 uji.
- **Karakteristik panjang teks (kata setelah preprocessing):** fakta rata-rata 266 (median 249), hoaks rata-rata 72 (median 21). Perbedaan ini sengaja ditangani, lihat bagian 2.
- File CSV gabungan (`data/dataset_kaggle.csv`) tidak ikut di-commit karena besar; buat ulang dengan `prepare_kaggle.py`.

## 2. Alur sistem

1. **Preprocessing** (`preprocess.py`): cleaning (HTML, URL, simbol, angka), case folding, tokenisasi, normalisasi kata tidak baku, penghapusan stopword.
2. **Pembersihan kebocoran label:** nama sumber (kompas, tempo, cnn, turnbackhoax, dst.), boilerplate portal ("baca juga", "advertising"), dan penanda artikel cek-fakta (narasi, penjelasan, hoaks, dst.) dibuang (`LEAK_WORDS`).
3. **Penyamaan panjang teks:** teks dipotong maksimal 100 kata, lalu tiap artikel fakta dipotong ke panjang acak yang diambil dari sebaran panjang hoaks (`--max-words 100 --match-length`). Tanpa langkah ini, model mencapai akurasi 99,2% tetapi salah menilai kalimat berita pendek: model sebagian besar belajar membedakan _panjang dan gaya teks_, bukan isinya.
4. **Fitur:** TF-IDF unigram + bigram (maks. 50.000 fitur).
5. **Model dibandingkan:** Naive Bayes, Logistic Regression, Linear SVM. Model terbaik dipilih berdasarkan macro-F1.
6. **Evaluasi:** Accuracy, Precision, Recall, F1-Score, confusion matrix. **Pengujian teks baru:** 4 kalimat di `train.py` dan input bebas di aplikasi web.

## 3. Cara menjalankan

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python prepare_kaggle.py          # unduh via kagglehub dan gabungkan -> data/dataset_kaggle.csv
python train.py --data data/dataset_kaggle.csv --max-per-class 5000 --max-words 100 --match-length
python app.py                     # buka http://127.0.0.1:5000
```

Hasil training: `models/hoax_model.joblib` dan folder `reports/` (`model_comparison.csv`, `classification_report.txt`, `confusion_matrix.png`, `top_words.csv`, `metrics.json`).
Jika nama kolom/label dataset lain berbeda: `--text-col`, `--label-col`, `--hoax-label`.

## 4. Hasil evaluasi

Data uji 1.996 (seimbang), seed 42, dengan penyamaan panjang teks.

| Model               | Accuracy   | Precision (hoaks) | Recall (hoaks) | F1 (hoaks) | Macro-F1   |
| ------------------- | ---------- | ----------------- | -------------- | ---------- | ---------- |
| Naive Bayes         | 0,9474     | 0,9617            | 0,9317         | 0,9465     | 0,9474     |
| Logistic Regression | 0,9534     | 0,9538            | 0,9528         | 0,9533     | 0,9534     |
| **Linear SVM**      | **0,9544** | 0,9539            | 0,9548         | 0,9543     | **0,9544** |

Model terpilih: Linear SVM. Confusion matrix: `reports/confusion_matrix.png`.

**Pengujian teks baru (4 kalimat buatan sendiri):** 3 benar, 1 salah. Pesan berantai pengobatan dan bantuan tunai terbaca hoaks; berita anggaran DPR terbaca fakta; **berita prakiraan cuaca BMKG salah terbaca hoaks** (skor 0,098, mendekati batas). Topik cuaca di luar cakupan data latih (berita politik).

## 5. Penggunaan web & API

- Web: tempel teks, tekan **Periksa teks**. Hasil berupa vonis, skor, dan teks dengan kata penentu yang diwarnai.
- API: `POST /api/predict` dengan JSON `{"text": "..."}`.

## 6. Inovasi (soal nomor 8)

- **Masalah:** hoaks menyebar cepat lewat pesan berantai, sementara verifikasi manual lambat.
- **Beda dengan solusi sejenis:** (1) hasil **bisa dijelaskan**, karena tiap kata diwarnai sesuai kontribusinya (bobot TF-IDF x koefisien model); (2) evaluasi **lebih jujur**: kebocoran label dibuang dan panjang teks disamakan, sehingga akurasi bukan hasil menebak dari panjang atau sumber teks.
- **Keterbatasan:** data hanya berita politik (cuaca, kesehatan, dll. di luar cakupan); hoaks berasal dari satu sumber (TurnBackHoax) dan fakta dari tiga portal sehingga sisa bias gaya penulisan masih mungkin ada; model membaca pola kata, bukan memeriksa kebenaran fakta; skor Linear SVM adalah perkiraan, bukan probabilitas murni.
- **Rencana pengembangan:** fine-tuning IndoBERT, tambah data topik kesehatan/bencana dan dari sumber hoaks lain, input URL berita, integrasi LLM/pencarian cek-fakta.

## 6b. Pembanding LLM: Gemini API (3 variasi prompt)

Selain model sendiri (SVM), project membandingkan LLM **Gemini** lewat API pada sampel data uji yang sama.

- **Prompt 1 - zero-shot:** meminta langsung HOAKS atau FAKTA.
- **Prompt 2 - few-shot:** prompt yang sama ditambah 4 contoh berlabel.
- **Prompt 3 - peran pemeriksa fakta:** meminta alasan singkat lalu vonis.
- Teks yang dilihat Gemini adalah teks asli (terbaca manusia) dengan perlakuan yang sama seperti SVM: tag `[HOAKS]`, URL, nama sumber, dan kata pembocor label dibuang, serta dipotong ke panjang isi yang setara.

```bash
export GEMINI_API_KEY="..."      # dari Google AI Studio, jangan di-commit
export GEMINI_MODEL="..."        # ID model free tier di akunmu
python train.py --data data/dataset_kaggle.csv --max-per-class 5000 --max-words 100 --match-length   # menghasilkan reports/test_set.csv
python gemini_eval.py --n 60 --delay 4
```

Hasil: `reports/gemini_comparison.csv` (tabel perbandingan) dan `reports/gemini_details.csv` (per teks). Di web, centang **Bandingkan dengan Gemini** untuk melihat vonis dan alasan Gemini berdampingan dengan SVM (fitur ini hanya aktif jika variabel lingkungan di atas diatur).
_Isi tabel hasil di sini setelah menjalankan `gemini_eval.py`._

## 7. Deploy

- **Render / Railway:** hubungkan repo GitHub, build `pip install -r requirements.txt`, start `gunicorn app:app`. Commit `models/hoax_model.joblib` ke repo agar web langsung bisa memprediksi.
- **PythonAnywhere:** upload project, buat web app Flask, arahkan WSGI ke `app`.

## 8. Checklist luaran

- [ ] Link repository GitHub (kode + README + link dataset)
- [ ] Link web yang sudah online
- [ ] Slide presentasi singkat (10 menit/kelompok)

> Di PythonAnywhere, simpan `GEMINI_API_KEY` dan `GEMINI_MODEL` di file WSGI (`os.environ[...] = ...` sebelum `from app import app`), bukan di repo.
