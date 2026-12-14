"""Text cleaning, Indonesian slang normalisation, complaint taxonomy and
n-gram mining utilities shared by the ETL pipeline and the dashboard.

The module is intentionally dependency-light (pandas, scikit-learn) so it can
be imported by the Streamlit app without pulling in a transformer model.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from typing import Iterable, Sequence

import pandas as pd

from src.config import NO_COMPLAINT

# ---------------------------------------------------------------------------
# 1. Cleaning
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#\w+")
_HTML_RE = re.compile(r"<[^>]+>")
_REPEATED_CHARS_RE = re.compile(r"(.)\1{2,}", re.IGNORECASE)
_REPEATED_PUNCT_RE = re.compile(r"([!?.,])\1+")
_SPACE_AROUND_PUNCT_RE = re.compile(r"\s+([,.!?%])")
_MULTISPACE_RE = re.compile(r"\s+")
_ALLOWED_RE = re.compile(r"[^a-z0-9\s.,!?%]")

# Emoji / pictographs are removed but this is done through unicode categories so
# no external package is required.
def _strip_symbols(text: str) -> str:
    cleaned = []
    for char in text:
        category = unicodedata.category(char)
        if category.startswith("S") or category in {"Cf", "Co", "Cn"}:
            cleaned.append(" ")
        else:
            cleaned.append(char)
    return "".join(cleaned)


def clean_text(text: object) -> str:
    """Normalise raw review text while preserving sentiment punctuation.

    Steps: decode HTML, lowercase, drop URLs/mentions/hashtags/markup, strip
    emojis, collapse repeated characters and spaces, and retain ``.,!?%``
    because they carry sentiment intensity (``!!!`` vs ``...``).
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    value = str(text)
    value = html.unescape(value)
    value = _HTML_RE.sub(" ", value)
    value = _URL_RE.sub(" ", value)
    value = _MENTION_RE.sub(" ", value)
    value = _HASHTAG_RE.sub(" ", value)
    value = _strip_symbols(value)
    value = value.lower()
    # Common unicode look-alikes / smart punctuation.
    value = (
        value.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\xa0", " ")
    )
    value = _ALLOWED_RE.sub(" ", value)
    value = _REPEATED_CHARS_RE.sub(r"\1", value)  # "kerenNNN" -> "keren"
    value = _REPEATED_PUNCT_RE.sub(r"\1", value)  # "!!!!" -> "!"
    value = _SPACE_AROUND_PUNCT_RE.sub(r"\1", value)
    value = _MULTISPACE_RE.sub(" ", value).strip()
    return value


# ---------------------------------------------------------------------------
# 2. Slang / abbreviation normalisation
# ---------------------------------------------------------------------------
SLANG_MAP: dict[str, str] = {
    # Negations & common particles
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "g": "tidak",
    "tdk": "tidak",
    "tak": "tidak",
    "bkn": "bukan",
    "blm": "belum",
    "blom": "belum",
    "udh": "sudah",
    "udah": "sudah",
    "dah": "sudah",
    "sdh": "sudah",
    "lg": "lagi",
    "lgi": "lagi",
    "jg": "juga",
    "jga": "juga",
    "tp": "tapi",
    "tpi": "tapi",
    "krn": "karena",
    "karna": "karena",
    "dgn": "dengan",
    "dg": "dengan",
    "utk": "untuk",
    "buat": "untuk",
    "sm": "sama",
    "sma": "sama",
    "dr": "dari",
    "dri": "dari",
    "ke": "ke",
    "di": "di",
    "kmrn": "kemarin",
    "skrg": "sekarang",
    "skrng": "sekarang",
    "bsk": "besok",
    "hrs": "harus",
    "bs": "bisa",
    "bsa": "bisa",
    "gmn": "bagaimana",
    "gimana": "bagaimana",
    "knp": "kenapa",
    "kenapa": "kenapa",
    "kalo": "kalau",
    "klo": "kalau",
    "kl": "kalau",
    "bgt": "banget",
    "bngt": "banget",
    "bget": "banget",
    "skli": "sekali",
    "bgs": "bagus",
    "baguss": "bagus",
    "jgn": "jangan",
    "jngn": "jangan",
    "usah": "tidak perlu",
    "gausah": "tidak perlu",
    "gabisa": "tidak bisa",
    "gakbisa": "tidak bisa",
    "gapapa": "tidak apa-apa",
    "gpp": "tidak apa-apa",
    "gppp": "tidak apa-apa",
    "y": "ya",
    "yaa": "ya",
    "sih": "sih",
    "deh": "deh",
    "dong": "dong",
    "nih": "ini",
    "tuh": "itu",
    "yg": "yang",
    "dapet": "dapat",
    "dpt": "dapat",
    "dapetin": "dapatkan",
    "bikin": "membuat",
    "bikinin": "membuatkan",
    "cepet": "cepat",
    "cepetan": "lebih cepat",
    "lama": "lama",
    "lamaan": "terlalu lama",
    "lemot": "lambat",
    "telat": "terlambat",
    "dgr": "dengar",
    "liat": "lihat",
    "coba": "coba",
    "cobain": "coba",
    "pake": "pakai",
    "pakek": "pakai",
    "make": "pakai",
    "nyampe": "sampai",
    "nyampai": "sampai",
    "sampe": "sampai",
    "smp": "sampai",
    "smpai": "sampai",
    "dipake": "dipakai",
    "kepake": "terpakai",
    "wanginya": "wanginya",
    "wanggi": "wangi",
    "parah": "parah",
    "bener": "benar",
    "beneran": "benar",
    "sbnrnya": "sebenarnya",
    "sebenernya": "sebenarnya",
    "bgtu": "begitu",
    "gitu": "begitu",
    "gini": "begini",
    "kyk": "seperti",
    "kayak": "seperti",
    "kaya": "seperti",
    "kayaknya": "sepertinya",
    "spt": "seperti",
    "mirip": "mirip",
    # E-commerce slang
    "ori": "original",
    "orii": "original",
    "kw": "tiruan",
    "kw1": "tiruan",
    "bnib": "baru tersegel",
    "cod": "bayar di tempat",
    "ongkir": "ongkos kirim",
    "ongkos": "ongkos",
    "packing": "kemasan",
    "packingan": "kemasan",
    "pkging": "kemasan",
    "bubblewrap": "bubble wrap",
    "bubel": "bubble wrap",
    "dus": "dus",
    "kardus": "kardus",
    "segel": "segel",
    "seal": "segel",
    "mantul": "mantap",
    "mantab": "mantap",
    "mantep": "mantap",
    "worth": "layak",
    "worthit": "layak",
    "rekomen": "rekomendasi",
    "recomended": "rekomendasi",
    "recommended": "rekomendasi",
    "seller": "penjual",
    "sellernya": "penjual",
    "olshop": "toko online",
    "cs": "layanan pelanggan",
    "custserv": "layanan pelanggan",
    "admin": "admin",
    "adm": "admin",
    "respon": "respons",
    "responnya": "respons",
    "fastrespon": "respons cepat",
    "fast respon": "respons cepat",
    "refund": "pengembalian dana",
    "retur": "pengembalian",
    "garansi": "garansi",
    "klaim": "klaim",
    "komplain": "keluhan",
    "komplen": "keluhan",
    "complain": "keluhan",
    "kualitasnya": "kualitas",
    "kwalitasnya": "kualitas",
    "kemasannya": "kemasan",
    "garansinya": "garansi",
    "refundnya": "pengembalian dana",
    "pelayanannya": "pelayanan",
    "adminnya": "admin",
    "biayanya": "biaya",
    "promonya": "promo",
    "vouchernya": "voucher",
    "diskonnya": "diskon",
    "responsif": "responsif",
    "responsifnya": "responsif",
    "chat": "hubungi",
    "wa": "whatsapp",
    "dm": "pesan langsung",
    "bales": "balas",
    "dibales": "dibalas",
    "balesan": "balasan",
    "baca": "baca",
    "cuek": "cuek",
    "judes": "tidak ramah",
    "jutek": "tidak ramah",
    "ramah": "ramah",
    # Product issues
    "rusak": "rusak",
    "cacat": "cacat",
    "retak": "retak",
    "pecah": "pecah",
    "penyok": "penyok",
    "penyet": "penyok",
    "remuk": "remuk",
    "hancur": "hancur",
    "bocor": "bocor",
    "tumpah": "tumpah",
    "mati": "mati",
    "error": "error",
    "eror": "error",
    "nyala": "menyala",
    "berfungsi": "berfungsi",
    "expired": "kedaluwarsa",
    "kadaluarsa": "kedaluwarsa",
    "kadaluwarsa": "kedaluwarsa",
    "breakout": "jerawat",
    "bruntusan": "jerawat",
    "iritasi": "iritasi",
    "perih": "perih",
    "gatal": "gatal",
    "alergi": "alergi",
    "tipis": "tipis",
    "transparan": "transparan",
    "jahitan": "jahitan",
    "jahitannya": "jahitan",
    "bahan": "bahan",
    "bahannya": "bahan",
    "ukuran": "ukuran",
    "ukurannya": "ukuran",
    "size": "ukuran",
    "warna": "warna",
    "warnanya": "warna",
    "foto": "foto",
    "deskripsi": "deskripsi",
    "ekspektasi": "ekspektasi",
    "sesuai": "sesuai",
    "beda": "berbeda",
    "bede": "berbeda",
    "mahal": "mahal",
    "kemahalan": "terlalu mahal",
    "murah": "murah",
    "diskon": "diskon",
    "promo": "promo",
    "voucher": "voucher",
    "cashback": "cashback",
    "harga": "harga",
    "harganya": "harga",
    "naik": "naik",
}

# Multi-word replacements are applied before single tokens.
_PHRASE_MAP: dict[str, str] = {
    "fast respon": "respons cepat",
    "free ongkir": "gratis ongkos kirim",
    "salah kirim": "salah kirim",
    "salah alamat": "salah alamat",
    "belum sampai": "belum sampai",
    "tidak sampai": "tidak sampai",
    "gak sampai": "tidak sampai",
    "bubble wrap": "bubble wrap",
    "bubble wrap": "bubble wrap",
    "customer service": "layanan pelanggan",
    "no complaint": "tidak ada keluhan",
}


def normalize_slang(text: str) -> str:
    """Expand common Indonesian slang/abbreviations on an already-cleaned text."""
    if not text:
        return ""

    value = f" {text} "
    for phrase, replacement in _PHRASE_MAP.items():
        value = re.sub(rf"\b{re.escape(phrase)}\b", replacement, value)

    tokens = re.findall(r"[a-z0-9]+|[.,!?%]", value)
    normalised = [SLANG_MAP.get(token, token) for token in tokens]

    result = " ".join(normalised)
    result = _SPACE_AROUND_PUNCT_RE.sub(r"\1", result)
    return _MULTISPACE_RE.sub(" ", result).strip()


def prepare_text(text: object) -> tuple[str, str]:
    """Return ``(clean_text, normalised_text)`` for a raw review."""
    cleaned = clean_text(text)
    return cleaned, normalize_slang(cleaned)


# ---------------------------------------------------------------------------
# 3. Complaint taxonomy
# ---------------------------------------------------------------------------
# Each rule is (regex, weight, human readable keyword). Higher weight means a
# stronger, more specific signal for the category.
COMPLAINT_RULES: dict[str, list[tuple[str, float, str]]] = {
    "Logistik & Pengiriman": [
        (r"\b(terlambat|lambat|kelamaan|lama|terlalu lama|lebih lama|baru tiba)\b", 2.5, "pengiriman terlambat"),
        (r"\b(tidak sampai|belum sampai|belum diterima|belum tiba|belum datang)\b", 3.0, "pesanan belum sampai"),
        (r"\b(belum diproses|belum dikirim|belum dikemas|belum dijemput|belum pickup)\b", 2.5, "pesanan belum diproses"),
        (r"\b(resi|nomor resi)\b", 1.2, "resi"),
        (r"\b(kurir|ekspedisi|jne|j&t|sicepat|anteraja|ninja|pos indonesia)\b", 2.0, "kurir/ekspedisi"),
        (r"\b(pengiriman|dikirim|kirim)\b", 1.2, "pengiriman"),
        (r"\b(transit|nyangkut|tertahan|ditahan)\b", 2.0, "paket tertahan"),
        (r"\b(salah alamat|salah kirim|salah tujuan|salah input|dikembalikan)\b", 3.0, "salah alamat"),
        (r"\b(hilang|tidak diterima|dinyatakan diterima|sudah diterima|status diterima)\b", 2.8, "paket hilang"),
        (r"\b(diantar|mengantar|dianter|antar|pengantaran)\b", 2.0, "proses antar"),
        (r"\b(ambil sendiri|di agen|agen|pickup|pick up|dikembalikan ke pengirim)\b", 2.2, "pengambilan di agen"),
        (r"\b(tidak ada update|tanpa update|resi tidak bergerak|resi diam|belum ada update)\b", 2.2, "resi tidak update"),
        (r"\b(estimasi|perkiraan datang)\b", 1.0, "estimasi pengiriman"),
        (r"\b(ongkos kirim|ongkir)\b", 1.2, "ongkos kirim"),
        (r"\b(paket|pesanan)\b", 0.4, "pesanan"),
        (r"\b(macet|sampai)\b", 0.5, "proses antar"),
    ],
    "Kualitas Produk": [
        (r"\b(rusak|cacat|retak|pecah|patah)\b", 2.5, "produk rusak/cacat"),
        (r"\b(tidak berfungsi|tidak menyala|mati|error|tidak bisa dipakai)\b", 3.0, "produk tidak berfungsi"),
        (r"\b(palsu|tiruan|kw|tidak original|bukan original)\b", 3.0, "indikasi produk palsu"),
        (r"\b(kualitas|kwalitas)\b", 1.5, "kualitas produk"),
        (r"\b(berbeda|tidak sesuai|tidak sama|beda dari foto)\b", 2.2, "tidak sesuai deskripsi"),
        (r"\b(tipis|transparan|murahan|getas|rapuh)\b", 1.8, "material di bawah ekspektasi"),
        (r"\b(jahitan|jahitannya|benang|cacat jahit)\b", 2.0, "jahitan bermasalah"),
        (r"\b(bahan|material)\b", 1.2, "bahan produk"),
        (r"\b(kedaluwarsa|expired|basi|bau tidak sedap|bau apek)\b", 2.8, "produk kedaluwarsa/bau"),
        (r"\b(jerawat|breakout|iritasi|perih|gatal|alergi|memerah|kering)\b", 2.5, "reaksi kulit"),
        (r"\b(cepat habis|baterai boros|baterai cepat habis|daya tahan)\b", 2.2, "daya tahan produk"),
        (r"\b(ukuran|size)\b", 1.0, "ukuran produk"),
        (r"\b(ukuran lebih kecil|lebih kecil dari|size chart|kekecilan|kebesaran)\b", 2.2, "ukuran tidak sesuai"),
        (r"\b(warna)\b", 0.8, "warna produk"),
        (r"\b(warna berubah|berubah warna|memudar|pudar)\b", 2.0, "warna berubah"),
        (r"\b(tidak menempel|tidak kuat|lepas|longgar|goyang)\b", 1.8, "komponen tidak kuat"),
        (r"\b(komponen kurang|kurang satu|tidak lengkap)\b", 2.4, "komponen tidak lengkap"),
        (r"\b(resleting|ritsleting|zipper|kancing|tombol)\b", 2.0, "komponen pakaian"),
        (r"\b(macet|seret|tidak bisa ditarik)\b", 2.0, "mekanisme macet"),
    ],
    "Kemasan & Kerusakan": [
        (r"\b(kemasan|packing|pengemasan)\b", 2.0, "kemasan"),
        (r"\b(bubble wrap|bubble|bubel|safety pad)\b", 2.2, "pelindung paket"),
        (r"\b(penyok|penyet|remuk|hancur|gepeng)\b", 2.8, "kemasan penyok"),
        (r"\b(dus|kardus|box)\b", 1.0, "dus/kardus"),
        (r"\b(bocor|tumpah|terbuka|segel rusak|segel lepas)\b", 3.0, "kemasan bocor/terbuka"),
        (r"\b(tidak tersegel|belum tersegel|segel terbuka)\b", 2.6, "segel tidak rapat"),
        (r"\b(tanpa pelindung|tanpa bubble|asal-asalan|asal asalan|minim)\b", 2.2, "packing minim"),
        (r"\b(pecah|rusak saat pengiriman|rusak di jalan)\b", 2.6, "rusak saat pengiriman"),
        (r"\b(isi berkurang|kurang isi|isi paket kurang|tidak lengkap)\b", 2.4, "isi tidak lengkap"),
    ],
    "Layanan Pelanggan": [
        (r"\b(layanan pelanggan|layanan|pelayanan)\b", 1.2, "layanan pelanggan"),
        (r"\b(admin|penjual|seller)\b", 1.2, "admin/penjual"),
        (r"\b(tidak dibalas|belum dibalas|tidak direspon|tidak merespons|diabaikan)\b", 3.0, "tidak direspons"),
        (r"\b(respons|respon|responsif|balasan|dibalas|balas)\b", 1.8, "respons"),
        (r"\b(keluhan|komplain|mengeluh)\b", 1.4, "keluhan"),
        (r"\b(pengembalian dana|refund|retur|pengembalian)\b", 2.2, "refund/retur"),
        (r"\b(garansi|klaim garansi|klaim)\b", 1.8, "klaim garansi"),
        (r"\b(tidak ramah|cuek|judes|kasar|dibentak)\b", 3.0, "petugas tidak ramah"),
        (r"\b(diblokir|digantung|diputus|tidak jelas|berbelit|ribet|susah dihubungi)\b", 2.5, "proses layanan berbelit"),
        (r"\b(solusi|penyelesaian|tanggung jawab)\b", 1.4, "solusi"),
        (r"\b(hubungi|menghubungi|whatsapp|chat)\b", 1.0, "kontak"),
        (r"\b(tidak ada kabar|belum ada kabar|follow up|diam)\b", 2.0, "tidak ada tindak lanjut"),
    ],
    "Harga & Promo": [
        (r"\b(harga|harganya)\b", 1.2, "harga"),
        (r"\b(mahal|terlalu mahal|kemahalan|overprice)\b", 2.5, "harga mahal"),
        (r"\b(naik harga|harga naik|harga berubah|harga turun|turun harga|turun jauh|fluktuatif|perlindungan harga)\b", 2.8, "harga berubah"),
        (r"\b(naik|mendadak)\b", 1.5, "harga naik"),
        (r"\b(promo|diskon|voucher|cashback|kupon)\b", 1.8, "promo"),
        (r"\b(tidak bisa dipakai|gagal dipakai|tidak berlaku|hangus)\b", 2.2, "promo tidak berlaku"),
        (r"\b(biaya tambahan|biaya tersembunyi|potongan|biaya|checkout)\b", 2.0, "biaya tambahan"),
        (r"\b(tidak sesuai harga|tidak sebanding|tidak worth it)\b", 2.0, "nilai tidak sebanding"),
        (r"\b(ongkos kirim|ongkir)\b", 1.0, "ongkos kirim"),
    ],
}

_COMPILED_RULES: dict[str, list[tuple[re.Pattern[str], float, str]]] = {
    category: [(re.compile(pattern), weight, label) for pattern, weight, label in rules]
    for category, rules in COMPLAINT_RULES.items()
}


def detect_complaint_category(
    text: str, sentiment: str | None = None, has_complaint: bool = True
) -> tuple[str, list[str], float]:
    """Classify a review into a business complaint category.

    Returns ``(category, matched_keywords, score)``. Reviews that are not
    negative (or have no detectable complaint signal) are mapped to
    ``Tidak Ada`` / ``Lainnya`` so root-cause charts stay meaningful.
    """
    if not has_complaint or sentiment in {"positive", "neutral"}:
        return NO_COMPLAINT, [], 0.0

    normalised = normalize_slang(clean_text(text))
    if not normalised:
        return "Lainnya", [], 0.0

    scores: dict[str, float] = {}
    matches: dict[str, list[str]] = {}
    for category, rules in _COMPILED_RULES.items():
        category_score = 0.0
        found: list[str] = []
        for pattern, weight, label in rules:
            hits = pattern.findall(normalised)
            if hits:
                # Diminishing returns for repeated mentions of the same cue.
                category_score += weight * (1.0 + 0.15 * (len(hits) - 1))
                if label not in found:
                    found.append(label)
        if category_score > 0:
            scores[category] = round(category_score, 3)
            matches[category] = found

    if not scores:
        return "Lainnya", [], 0.0

    best = max(scores, key=scores.get)
    ordered = sorted(matches[best], key=lambda word: -len(word))
    # Require a minimum amount of evidence to avoid random keyword noise.
    if scores[best] < 1.5:
        return "Lainnya", ordered[:4], scores[best]
    return best, ordered[:4], scores[best]


def detect_complaint_for_row(text: str, sentiment: str) -> tuple[str, str, str]:
    """Convenience helper used by vectorised ETL code."""
    category, keywords, _ = detect_complaint_category(text, sentiment)
    return category, ", ".join(keywords), ""


# ---------------------------------------------------------------------------
# 4. Stopwords & n-gram mining
# ---------------------------------------------------------------------------
STOPWORDS: set[str] = {
    "ada", "adalah", "adanya", "adapun", "agak", "agar", "akan", "aku", "akhir",
    "akhirnya", "ala", "alamat", "akhir", "antar", "antara", "apabila", "apalagi",
    "apapun", "atau", "atas", "awal", "awalnya", "bagaimana", "bagi", "bahkan",
    "bahwa", "baik", "bakal", "banyak", "baru", "baru", "begini", "begitu",
    "beliau", "bentuk", "bersama", "betul", "bila", "bilang", "bisa", "boleh",
    "buat", "bukan", "bunga", "cara", "cukup", "dah", "dalam", "dan", "dapat",
    "dari", "daripada", "datang", "deh", "dek", "demi", "demikian", "dengan",
    "di", "dia", "diantara", "diantaranya", "dibalik", "dengan", "dong", "dua",
    "dulu", "dulunya", "engkau", "hal", "hampir", "hanya", "hari", "harus",
    "hei", "ia", "ialah", "ini", "itu", "jadi", "jangan", "jauh", "jelas",
    "juga", "jujur", "kala", "kalau", "kalian", "kami", "kamu", "kan", "karena",
    "kayak", "ke", "kecil", "kemudian", "kenapa", "kepada", "kini", "kita",
    "kok", "kurang", "lagi", "lain", "lainnya", "lalu", "lebih",
    "maka", "makin", "malah", "mampu", "mana", "manapun", "masa", "masih",
    "mau", "maupun", "memang", "membuat", "menjadi", "menurut", "mereka",
    "meski", "meskipun", "mungkin", "nah", "namun", "nanti", "nyaris", "oleh",
    "orang", "pada", "padahal", "paling", "para", "pasti", "per", "pernah",
    "pun", "punya", "rasanya", "rupanya", "saat", "saatnya", "saja", "saling",
    "sama", "sampai", "sangat", "saya", "sebab", "sebelum", "sebelumnya",
    "sebuah", "secara", "sedang", "sedikit", "sehingga", "sejak", "sekali",
    "selama", "selalu", "seluruh", "semakin", "semua", "sempat", "sendiri",
    "sengaja", "seolah", "seperti", "sering", "sesuai", "setelah", "setiap",
    "siapa", "sih", "sini", "situ", "sudah", "supaya", "tadi", "tahu", "tahun",
    "tanpa", "tapi", "telah", "tentang", "tentu", "terlalu", "tertentu",
    "tiap", "tidak", "toh", "tuh", "untuk", "via", "waktu", "walau",
    "walaupun", "yang", "ya", "yaitu", "yakin", "yakni", "dia", "kau", "ku",
    "kamu", "kita", "kami", "anda", "belum", "sangat", "banget", "cuma",
    "hanya", "saja", "juga", "masih", "terus", "terlalu", "sekalian", "punya",
    "pakai", "dipakai", "bikin", "membuat", "dapat", "dapet", "kasih",
    "dikasih", "diberi", "beli", "dibeli", "jual", "dijual",
    # Domain-generic words that add no root-cause signal
    "tokonya", "olshop", "nomor", "nomornya", "kak", "kakak", "gan",
    "sis", "bunda", "satu", "dua",
    "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
    "sepuluh", "hari", "minggu", "bulan", "jam", "menit", "kali", "orang",
    "sesuatu", "hal", "banget", "sangat", "terima", "terimakasih", "makasih",
    "sama", "sekali", "banget", "bintang", "review", "ulasan", "komentar",
    # Generic sentiment / filler tokens
    "lumayan", "bayar", "segini", "ujung", "pas", "siap", "kecewa", "puas",
    "bagus", "jelek", "mantap", "worth", "layak", "recommended", "rekomendasi",
    "pelanggan", "it", "banget", "sekali", "banyak", "sedikit", "standar",
    "pelayanannya", "status", "kenyataannya", "weekend", "dikirim", "diubah",
}
# Never remove these short but highly meaningful tokens.
KEEP_TOKENS: set[str] = {"ori", "kw", "cs", "cod", "cod", "jne", "jnt", "wa"}

# Boilerplate closing phrases add noise to n-gram mining. These tokens are
# dropped only when ranking topic phrases, not from the review itself.
NGRAM_NOISE: set[str] = {
    "kapok", "belanja", "sumpah", "kesel", "semoga", "solusi", "ribet",
    "sayang", "coba", "petunjuk", "bintang", "biar", "dibaca", "tolong",
    "diperbaiki", "pengalaman", "terburuk", "apes", "padahal", "mikir",
    "diulangi", "pembeli", "nyangka", "separah", "niatnya", "excitated",
    "jujurly", "serius", "duh", "kecewa", "lumayan", "bayar", "segini",
    "ujung", "pas", "siap", "bagus", "puas", "mantap", "worth", "layak",
    "it", "refund", "pengembalian", "dana", "weekend", "jakarta", "bandung",
    "surabaya", "medan", "yogyakarta", "makassar", "tangerang", "semarang",
    "kenyataannya", "tindak", "lanjut", "pelayanannya", "status", "zzz",
}

# Function words are allowed inside a phrase but never at the edges: this
# removes fragments such as "kirim dari hari" or "penjual cuma pakai".
NGRAM_EDGE_STOP: set[str] = {
    "yang", "di", "ke", "dari", "saya", "aku", "kami", "ini", "itu", "sudah",
    "udah", "masih", "tapi", "dan", "atau", "untuk", "buat", "dengan", "ada",
    "juga", "karena", "padahal", "jadi", "cuma", "hanya", "banget", "sangat",
    "sekali", "agak", "lebih", "paling", "sempat", "akan", "pun", "ya", "sih",
    "deh", "dong", "lah", "kah", "nya", "bilang", "hari", "minggu", "bulan",
    "jam", "menit", "kali", "baru", "pernah", "datang", "pakai", "tanpa",
    "rumah", "mau", "bisa", "isi", "isinya", "ubah", "berubah", "menyuruh",
    "tanggal", "sekarang", "lalu", "tadi", "persen", "ditunggu", "ditaruh",
    "tinggal",
}

# Fillers removed from inside clauses so mined phrases stay tight:
# "segel sudah lepas" -> "segel lepas".
NGRAM_FILLER: set[str] = {
    "saya", "aku", "kami", "kita", "cuma", "hanya", "sudah", "udah", "masih",
    "sempat", "akan", "baru", "pernah", "banget", "sangat", "sekali", "agak",
    "lebih", "paling", "malah", "tadi", "sekarang", "tanggal", "persen",
    "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
    "sepuluh", "dari", "bubble", "wrap", "ribu", "juta", "persen",
}

# A phrase may not end with a negation or auxiliary: "paket belum" is a
# fragment, while "belum sampai" is a valid root-cause phrase.
NGRAM_BAD_FINAL: set[str] = {"belum", "tidak", "kurang", "bukan", "sudah", "masih"}

# Phrases must contain at least one operational cue. This prevents generic
# sentence fragments from dominating the root-cause chart.
ISSUE_VOCAB: set[str] = {
    "terlambat", "telat", "lambat", "lama", "belum", "sampai", "resi",
    "kurir", "kirim", "pengiriman", "transit", "hilang", "diantar", "alamat",
    "gudang", "ekspedisi", "nyangkut", "tertahan", "dikembalikan", "salah",
    "rusak", "cacat", "retak", "pecah", "patah", "mati", "error", "palsu",
    "tiruan", "kualitas", "tipis", "jahitan", "bahan", "ukuran", "warna",
    "bocor", "penyok", "kemasan", "packing", "dus", "kardus", "segel",
    "tergores", "getas", "bau", "kedaluwarsa", "kadaluarsa", "basi",
    "jerawat", "iritasi", "perih", "gatal", "alergi", "breakout",
    "admin", "penjual", "respons", "dibalas", "garansi", "komplain",
    "keluhan", "layanan", "refund", "pengembalian", "klaim", "cuek",
    "judes", "ditolak", "diabaikan", "dipersulit", "berbelit", "diam",
    "konfirmasi", "mahal", "harga", "promo", "voucher", "diskon", "cashback",
    "ongkir", "biaya", "checkout", "naik", "turun", "berubah", "hangus",
    "minim", "asal", "lapis", "terbuka", "lepas", "sobek", "remuk", "basah",
    "tumpah", "lengkap", "tidak", "kurang",
}

_TOKEN_RE = re.compile(r"[a-z][a-z0-9]{1,}")
_NGRAM_TEXT_RE = re.compile(r"\b[a-z][a-z0-9]*\b")
_NGRAM_TOKEN_RE = re.compile(r"[a-z][a-z0-9]+")
_CLAUSE_SPLIT_RE = re.compile(
    r"[.,!?;:]|\b(?:tapi|tetapi|namun|dan|karena|padahal|jadi|lalu|kemudian|"
    r"meski|walaupun|kalau|sementara)\b",
    re.IGNORECASE,
)


def _ngram_corpus(text: str) -> str:
    """Return clause-level token text used for n-gram mining.

    Clauses are split on punctuation/conjunctions so phrases never span two
    ideas, and light fillers are removed to keep phrases compact.
    """
    base = strip_boilerplate(normalize_slang(clean_text(text)))
    clauses: list[str] = []
    for segment in _CLAUSE_SPLIT_RE.split(base):
        tokens = [
            token
            for token in _NGRAM_TOKEN_RE.findall(segment)
            if token not in NGRAM_FILLER
        ]
        if tokens:
            clauses.append(" ".join(tokens))
    return " zzz ".join(clauses)


def _topic_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for token in _TOKEN_RE.findall(text):
        if len(token) < 2:
            continue
        if token in STOPWORDS and token not in KEEP_TOKENS:
            continue
        if token.isdigit():
            continue
        tokens.append(token)
    return tokens


_CLOSING_RE = re.compile(
    r"\b(kecewa|kapok|bintang|semoga|tolong|sayang|worth it|tindak lanjut|"
    r"respon dong|mikir dua kali|pengalaman terburuk|jangan diulangi|bikin kesel|"
    r"gak nyangka|padahal review lain|mau refund|sumpah|admin tolong|"
    r"terima kasih|makasih)\b",
    re.IGNORECASE,
)


def strip_boilerplate(text: str) -> str:
    """Remove trailing closing sentences such as "Kecewa banget.".

    Only trailing sentences are removed so operational details at the start of
    a review are preserved.
    """
    if not text:
        return text
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]
    while len(sentences) > 1 and _CLOSING_RE.search(sentences[-1]):
        sentences.pop()
    return " ".join(sentences)


def extract_negative_ngrams(
    texts: Sequence[str], top_n: int = 15, min_df: int = 2
) -> pd.DataFrame:
    """Mine the most representative bigrams/trigrams from negative reviews.

    Candidate phrases are scored with TF-IDF (sublinear term frequency) and
    ranked by the number of reviews that mention them. Function words are kept
    inside phrases so results read naturally (``pesanan belum dikirim`` instead
    of ``pesanan dikirim``), while boilerplate closings and generic fragments
    are filtered out.
    """
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    empty = pd.DataFrame(columns=["ngram", "n_words", "frequency", "score", "rank"])
    corpus = [_ngram_corpus(text) for text in texts if str(text).strip()]
    corpus = [doc for doc in corpus if doc.strip()]
    if len(corpus) < 2:
        return empty

    min_doc = max(2, min(min_df, max(2, len(corpus) // 10)))
    token_pattern = r"(?u)\b[a-z][a-z0-9]+\b"

    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(2, 3),
            min_df=1,
            max_df=0.95,
            max_features=15000,
            token_pattern=token_pattern,
            sublinear_tf=True,
        )
        tfidf = vectorizer.fit_transform(corpus)
        if tfidf.shape[1] == 0:
            return empty
        features = vectorizer.get_feature_names_out()
        scores = tfidf.sum(axis=0).A1
        doc_freq = (tfidf > 0).sum(axis=0).A1
    except ValueError:
        return empty

    counts = CountVectorizer(
        vocabulary=vectorizer.vocabulary_,
        ngram_range=(2, 3),
        token_pattern=token_pattern,
    )
    raw_freq = counts.fit_transform(corpus).sum(axis=0).A1

    frame = pd.DataFrame(
        {
            "ngram": features,
            "n_words": [len(gram.split()) for gram in features],
            "frequency": raw_freq.astype(int),
            "doc_frequency": doc_freq.astype(int),
            "score": scores.astype(float),
        }
    )
    frame = frame[frame["doc_frequency"] >= min_doc].copy()
    if frame.empty:
        return empty

    tokens = frame["ngram"].str.split()
    edge_ok = tokens.map(
        lambda parts: parts[0] not in NGRAM_EDGE_STOP
        and parts[-1] not in NGRAM_EDGE_STOP
        and parts[-1] not in NGRAM_BAD_FINAL
    )
    noise_ok = tokens.map(lambda parts: not (set(parts) & NGRAM_NOISE))
    issue_ok = tokens.map(lambda parts: bool(set(parts) & ISSUE_VOCAB))
    frame = frame[edge_ok & noise_ok & issue_ok].copy()
    if frame.empty:
        return empty

    frame = frame.sort_values(
        ["doc_frequency", "n_words", "frequency", "score"],
        ascending=False,
    ).reset_index(drop=True)

    # Keep one representative per nested phrase family: "pesanan belum
    # dikirim" supersedes both "pesanan belum" and "belum dikirim".
    generic_subjects = {"paket", "pesanan", "barang", "produk"}
    keep_rows: list[int] = []
    for idx, row in frame.iterrows():
        gram = f" {row['ngram']} "
        parts = row["ngram"].split()
        # "transit sampai" is a clause fragment; only negated forms such as
        # "belum sampai" describe a real delivery failure.
        if parts[-1] == "sampai" and not ({"belum", "tidak"} & set(parts)):
            continue
        content = set(parts) - generic_subjects
        redundant = any(
            gram in f" {frame.loc[kept, 'ngram']} "
            or f" {frame.loc[kept, 'ngram']} " in gram
            or (
                content
                and content
                < (set(frame.loc[kept, "ngram"].split()) - generic_subjects)
            )
            for kept in keep_rows
        )
        if redundant:
            continue
        keep_rows.append(idx)
        if len(keep_rows) >= top_n:
            break

    result = frame.loc[keep_rows].copy()
    result["rank"] = range(1, len(result) + 1)
    return result[["ngram", "n_words", "frequency", "score", "rank"]].reset_index(drop=True)


def top_terms_per_category(
    texts: Iterable[str], top_n: int = 5
) -> dict[str, list[tuple[str, int]]]:
    """Small helper for word clouds / term chips (kept for extensibility)."""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(_topic_tokens(normalize_slang(clean_text(text))))
    return {"terms": counter.most_common(top_n)}
