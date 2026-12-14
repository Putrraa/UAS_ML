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


# ---- Pembantu untuk pembanding LLM (Gemini) ----
_LEAK_RE = re.compile(
    r"\b(?:" +
    "|".join(sorted(map(re.escape, LEAK_WORDS), key=len, reverse=True)) +
    r")\b", re.I)


def sanitize_for_llm(text) -> str:
    """Teks tetap terbaca manusia, tetapi tanpa tag [HOAKS], URL, nama sumber, dan kata pembocor label
    (perlakuan yang sama dengan yang dialami model SVM)."""
    t = BRACKET.sub(" ", URL.sub(" ", HTML.sub(" ", str(text))))
    return re.sub(r"\s+", " ", _LEAK_RE.sub(" ", t)).strip()


def raw_prefix(text, k) -> str:
    """Awalan teks asli yang setara dengan k kata pertama hasil preprocessing (agar LLM melihat isi yang sama dengan SVM)."""
    words = sanitize_for_llm(text).split()
    lo, hi = 1, max(len(words), 1)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(preprocess(" ".join(words[:mid])).split()) >= k:
            hi = mid
        else:
            lo = mid + 1
    return " ".join(words[:lo])
