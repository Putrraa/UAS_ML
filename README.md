# Deteksi Berita Hoaks Berbahasa Indonesia dengan Klasifikasi Teks Berbasis Web Flask

UAS Kecerdasan Buatan 2026/2027 - Politeknik Negeri Malang PSDKU Kediri (D3 Manajemen Informatika)
Topik: **NLP** | Platform: **Aplikasi web (Flask)**

## 1. Dataset
- **Sumber:** IDNHoaxCorpus (Universitas Muhammadiyah Ponorogo, 2020), lisensi MIT - https://github.com/9uz/IDNHoaxCorpus
- **Sitasi:** Arifin dkk., "Hoax Identification of Indonesian Tweeters using Ensemble Classifier", Journal of Information Systems and Telecommunication, vol. 11 no. 2, 2023, doi:10.52547/jist.33532.11.42.94
- **Karakteristik:** 4.617 tweet berbahasa Indonesia (rata-rata sekitar 19 kata) dengan label `hoax` (3.042), `valid` (730), dan `?` (845, tidak berlabel).
- **Yang dipakai:** baris berlabel `hoax`/`valid` saja, dengan teks kosong dibuang. Hasilnya 3.757 baris (3.041 hoaks, 716 valid), disimpan di `data/dataset.csv` (kolom `topik`, `tweet`, `label`). Setelah deduplikasi dan filter panjang teks, tersisa 3.694 untuk training dan testing.
- **Catatan:** kelas tidak seimbang (sekitar 81% hoaks), jadi model terbaik dipilih berdasarkan **macro-F1**, dan Logistic Regression/SVM memakai `class_weight="balanced"`.
- Dataset alternatif yang lebih besar (berita politik, Kaggle): https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news. Jalankan `train.py` dengan CSV tersebut jika ingin dipakai.

## 2. Alur sistem
1. **Preprocessing** (`preprocess.py`): cleaning (HTML, URL, simbol, angka), case folding, tokenisasi, normalisasi kata tidak baku, penghapusan stopword.
2. **Pembersihan kebocoran label:** nama sumber (kompas, tempo, turnbackhoax, dst.) dan penanda artikel cek-fakta (narasi, penjelasan, hoaks, dst.) dibuang agar model belajar dari isi berita, bukan dari gaya situsnya. Daftarnya ada di `LEAK_WORDS`.
3. **Fitur:** TF-IDF unigram + bigram (maks. 50.000 fitur).
4. **Model dibandingkan:** Naive Bayes, Logistic Regression, Linear SVM (split 80/20 stratified).
5. **Evaluasi:** Accuracy, Precision, Recall, F1-Score, confusion matrix.
6. **Pengujian teks baru:** `train.py` menguji 4 teks baru; aplikasi web menguji teks apa pun.

## 3. Cara menjalankan

Untuk dataset Kaggle: `pip install kagglehub`, lalu `python prepare_kaggle.py` dan `python train.py --data data/dataset_kaggle.csv --max-per-class 5000`.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py --data data/dataset.csv
python app.py          # buka http://127.0.0.1:5000
```
Jika nama kolom/label berbeda, atur manual:
```bash
python train.py --data data/dataset.csv --text-col content --label-col label --hoax-label 1
```
Dataset sudah disertakan di `data/dataset.csv` dan model sudah terlatih. Untuk melatih ulang atau memakai dataset lain, `train.py` mencetak mapping label di awal. **Pastikan "1 = hoaks" sudah benar** sebelum lanjut.
Dataset besar dan laptop lambat? Tambahkan `--max-per-class 5000`.

Hasil training tersimpan di `models/hoax_model.joblib` dan `reports/` (`model_comparison.csv`, `classification_report.txt`, `confusion_matrix.png`, `top_words.csv`, `metrics.json`).

## 4. Hasil evaluasi
Split 80/20 stratified (739 data uji), seed 42.

| Model | Accuracy | Precision (hoaks) | Recall (hoaks) | F1 (hoaks) | Macro-F1 |
|---|---|---|---|---|---|
| Naive Bayes | 0.8241 | 0.8543 | 0.9430 | 0.8965 | 0.6555 |
| **Logistic Regression** | 0.8024 | 0.8868 | 0.8660 | 0.8763 | **0.6932** |
| Linear SVM | 0.7984 | 0.8771 | 0.8727 | 0.8749 | 0.6779 |

Model terpilih: Logistic Regression (macro-F1 tertinggi). Confusion matrix ada di `reports/confusion_matrix.png`.
Kelas `valid` jauh lebih sulit dikenali (F1 sekitar 0,51) karena datanya sedikit. Ini keterbatasan yang perlu disebutkan saat presentasi.

## 5. Penggunaan web & API
- Web: tempel teks, tekan **Periksa teks**. Hasil berupa vonis, skor hoaks, dan teks dengan kata penentu yang diwarnai.
- API: `POST /api/predict` dengan JSON `{"text": "..."}`.

## 6. Inovasi (soal nomor 8)
- **Masalah:** hoaks menyebar cepat lewat pesan berantai, sementara verifikasi manual lambat.
- **Beda dengan solusi sejenis:** banyak demo hanya mengeluarkan label. Di sini hasil **bisa dijelaskan**: tiap kata diberi warna sesuai kontribusinya (bobot TF-IDF x koefisien model), sehingga pengguna tahu alasan vonis. Pembersihan kata pembocor label juga membuat evaluasi lebih jujur.
- **Keterbatasan:** data berupa tweet, bukan artikel berita utuh; kelas valid sedikit (F1 sekitar 0,51) dan model cenderung menilai teks baru sebagai hoaks, terutama teks formal gaya media resmi (domain berbeda dari data latih); model membaca pola kata, bukan memeriksa kebenaran fakta; hoaks baru dengan gaya berbeda bisa lolos; sumber hoaks dan fakta berbeda sehingga sisa bias gaya penulisan masih mungkin ada.
- **Rencana pengembangan:** fine-tuning IndoBERT, tambah dataset topik kesehatan/bencana, input URL berita, integrasi LLM/pencarian cek-fakta.

## 7. Deploy
- **Render / Railway:** hubungkan repo GitHub, build `pip install -r requirements.txt`, start `gunicorn app:app`. Commit `models/hoax_model.joblib` ke repo agar web langsung bisa memprediksi.
- **PythonAnywhere:** upload project, buat web app Flask, arahkan WSGI ke `app`.

## 8. Checklist luaran
- [ ] Link repository GitHub (kode + README + link dataset)
- [ ] Link web yang sudah online
- [ ] Slide presentasi singkat (waktu presentasi hanya 10 menit/kelompok)
