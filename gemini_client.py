"""Pemanggil Gemini API lewat REST (library `requests`). Kunci dan model dibaca dari environment variable:
    GEMINI_API_KEY  -> kunci dari Google AI Studio (JANGAN di-commit ke GitHub)
    GEMINI_MODEL    -> ID model yang tersedia di free tier akunmu (cek ai.google.dev)
"""
import os
import re
import time

import requests

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

FEWSHOT = [
    ("Beredar pesan berantai bahwa semua warga akan menerima uang tunai Rp5 juta, klik tautan dan isi data pribadi sekarang.", "HOAKS"),
    ("DPR menyetujui RUU anggaran setelah pembahasan bersama pemerintah dalam rapat paripurna yang dihadiri anggota dewan.", "FAKTA"),
    ("Viral klaim vaksin mengandung chip pelacak berdasarkan dokumen rahasia yang bocor, share sebelum dihapus.", "HOAKS"),
    ("Komisi Pemilihan Umum menetapkan jadwal tahapan pilkada dalam rapat pleno terbuka sesuai peraturan yang berlaku.", "FAKTA"),
]

PROMPT_NAMES = {1: "Prompt 1 - zero-shot", 2: "Prompt 2 - few-shot", 3: "Prompt 3 - peran pemeriksa fakta + alasan"}


class GeminiError(Exception):
    pass


def configured() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") and os.environ.get("GEMINI_MODEL"))


def build_prompt(pid: int, text: str) -> str:
    if pid == 1:
        return ("Tugas: klasifikasikan teks berita berbahasa Indonesia berikut sebagai HOAKS atau FAKTA.\n"
                "Jawab hanya dengan satu kata: HOAKS atau FAKTA.\n\n"
                f"Teks:\n{text}\n\nJawaban:")
    if pid == 2:
        shots = "".join(f"Teks: {t}\nJawaban: {a}\n\n" for t, a in FEWSHOT)
        return ("Klasifikasikan teks berita berbahasa Indonesia sebagai HOAKS atau FAKTA. "
                "Jawab hanya dengan satu kata.\n\n" + shots + f"Teks: {text}\nJawaban:")
    if pid == 3:
        return ("Kamu adalah pemeriksa fakta berpengalaman di Indonesia. Nilai teks berikut. Pertimbangkan klaim yang dibuat, "
                "apakah ada sumber yang jelas, nada bahasa (ajakan menyebarkan, kepanikan, klaim berlebihan), dan kewajaran isi.\n"
                "Tulis alasan singkat (maksimal 2 kalimat), lalu pada baris terakhir tulis persis 'VONIS: HOAKS' atau 'VONIS: FAKTA'.\n\n"
                f"Teks:\n{text}")
    raise ValueError("pid harus 1, 2, atau 3")


def parse_label(output: str, pid: int):
    """Kembalikan 'hoax', 'fakta', atau None bila jawaban tidak bisa dibaca."""
    up = (output or "").upper()
    found = re.findall(r"VONIS\s*:\s*\**\s*(HOAKS|HOAX|FAKTA)", up) if pid == 3 else []
    if not found:
        found = re.findall(r"\b(HOAKS|HOAX|FAKTA)\b", up)
    if not found:
        return None
    pick = found[-1] if pid == 3 else found[0]
    return "hoax" if pick in ("HOAKS", "HOAX") else "fakta"


def generate(prompt: str, model=None, api_key=None, max_tokens=1024, retries=4) -> str:
    model = model or os.environ.get("GEMINI_MODEL")
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not model or not key:
        raise GeminiError("GEMINI_API_KEY / GEMINI_MODEL belum diatur")
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens}}
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    wait = 5
    for attempt in range(retries + 1):
        try:
            r = requests.post(API_URL.format(model=model), headers=headers, json=body, timeout=60)
        except requests.RequestException as e:
            if attempt == retries:
                raise GeminiError(f"Koneksi gagal: {type(e).__name__}")
            time.sleep(wait); wait *= 2
            continue
        if r.status_code in (429, 500, 503) and attempt < retries:
            time.sleep(wait); wait *= 2
            continue
        if r.status_code != 200:
            raise GeminiError(f"HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, TypeError):
            raise GeminiError("Respons kosong atau diblokir: " + str(data.get("promptFeedback") or data.get("candidates"))[:200])


def classify(text: str, pid: int, **kw):
    out = generate(build_prompt(pid, text), **kw)
    return parse_label(out, pid), out
