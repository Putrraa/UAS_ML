"""Preprocessing teks berita berbahasa Indonesia: cleaning, tokenisasi, normalisasi, stopword."""
import re

URL = re.compile(r"https?://\S+|www\.\S+")
HTML = re.compile(r"<[^>]+>")
BRACKET = re.compile(r"\[[^\]]{0,25}\]")  # label seperti [SALAH], [HOAKS], [1]

STOPWORDS = set("""
yang dan di ke dari ini itu untuk dengan pada adalah dalam akan juga atau ada tidak saya kami kita
mereka dia ia anda oleh sebagai karena agar bahwa telah sudah masih lebih sangat para saat serta
namun tetapi jika kalau hanya bisa dapat harus setelah sebelum hingga antara lain yaitu yakni
tersebut dll dsb nya pun lah kah apa siapa mana kapan bagaimana sebuah seorang suatu
""".split())

# Kamus normalisasi kata tidak baku / singkatan (silakan tambah)
SLANG = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "tdk": "tidak",
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "krn": "karena",
    "jgn": "jangan",
    "sdh": "sudah",
    "blm": "belum",
    "bgt": "banget",
    "dr": "dari",
    "dlm": "dalam",
    "tp": "tetapi",
    "jd": "jadi",
    "org": "orang",
    "pemda": "pemerintah",
    "pemprov": "pemerintah",
}

# Kata/penanda yang membocorkan label (nama sumber & struktur artikel cek-fakta).
# Dibuang supaya model belajar dari ISI berita, bukan dari gaya situs sumbernya.
LEAK_WORDS = set("""
turnbackhoax mafindo kompas tempo detik detikcom antaranews cnn com co
baca advertising scroll lanjutkan simak
narasi penjelasan kesimpulan referensi kategori klarifikasi cekfakta
hoaks hoax disinformasi misinformasi salah fakta
""".split())


def clean_text(text) -> str:
    t = HTML.sub(" ", str(text))
    t = URL.sub(" ", t)
    t = BRACKET.sub(" ", t)
    t = re.sub(r"@\w+", " ", t.lower())
    t = re.sub(r"[^a-z\s]", " ", t)  # buang angka, tanda baca, simbol
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text) -> list:
    return clean_text(text).split()


def preprocess(text) -> str:
    """cleaning -> tokenisasi -> normalisasi -> hapus stopword & kata pembocor label."""
    out = []
    for tok in tokenize(text):
        tok = SLANG.get(tok, tok)
        if len(tok) < 2 or tok in STOPWORDS or tok in LEAK_WORDS:
            continue
        out.append(tok)
    return " ".join(out)
