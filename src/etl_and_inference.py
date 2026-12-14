"""End-to-end ETL + sentiment inference + topic mining pipeline.

Usage
-----
    python src/etl_and_inference.py
    python src/etl_and_inference.py --input data/kaggle_reviews.csv
    python src/etl_and_inference.py --synthetic-count 500 --batch-size 32

The script:
1. Generates a realistic Indonesian e-commerce review dataset (fallback) or
   reads a user supplied CSV.
2. Cleans and normalises the text while preserving sentiment punctuation.
3. Runs batched IndoRoBERTa sentiment inference (with a transparent fallback).
4. Maps negative reviews to business complaint categories.
5. Mines TF-IDF ranked bigrams/trigrams from negative reviews.
6. Writes everything to ``data/voc_analytics.db`` (SQLite).
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Allow ``python src/etl_and_inference.py`` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATA_DIR,
    DB_PATH,
    DEFAULT_SYNTHETIC_COUNT,
    INFERENCE_BATCH_SIZE,
    MODEL_NAME,
    NO_COMPLAINT,
    PRODUCT_CATEGORIES,
    RANDOM_SEED,
    SAMPLE_CSV_PATH,
)
from src.sentiment import SentimentEngine  # noqa: E402
from src.text_processing import (  # noqa: E402
    clean_text,
    detect_complaint_category,
    extract_negative_ngrams,
    normalize_slang,
)

logger = logging.getLogger("voc.pipeline")


# ===========================================================================
# 1. Synthetic data generator
# ===========================================================================
PRODUCTS: dict[str, list[str]] = {
    "Elektronik": [
        "TWS SoundCore A2",
        "Powerbank Baseus 20.000mAh",
        "Smartwatch Xiaomi Redmi Watch 4",
        "Kipas Angin Mini USB",
        "Lampu LED Strip RGB",
        "Mouse Wireless Logitech M170",
        "Blender Portable 600ml",
        "Speaker Bluetooth JBL Go 3",
        "Charger GaN 65W",
        "Webcam Full HD 1080p",
    ],
    "Fashion": [
        "Kaos Oversize Cotton Combed 30s",
        "Hijab Voal Premium",
        "Sepatu Sneakers Putih",
        "Celana Cargo Jogger",
        "Tas Selempang Kanvas",
        "Dress Midi Linen",
        "Sandal EVA Unisex",
        "Kemeja Linen Korea",
        "Jaket Bomber Waterproof",
        "Topi Baseball Adjustable",
    ],
    "Skincare": [
        "Serum Niacinamide 10%",
        "Sunscreen SPF 50 PA++++",
        "Facial Wash Gentle Cleanser",
        "Toner Centella Asiatica",
        "Moisturizer Ceramide",
        "Lip Tint Velvet",
        "Clay Mask Charcoal",
        "Body Lotion Whitening",
        "Sheet Mask Aloe Vera",
        "Acne Spot Treatment",
    ],
    "Rumah Tangga": [
        "Rak Bumbu Dapur",
        "Set Wadah Makanan",
        "Keset Anti Slip",
        "Lampu Tidur Sensor",
        "Tempat Sampah Sensor",
        "Gantungan Baju Stainless",
        "Vacuum Cleaner Mini",
        "Set Pisau Dapur",
        "Rak Sepatu 4 Tingkat",
        "Dispenser Sabun Otomatis",
    ],
}

SELLERS: dict[str, list[str]] = {
    "Elektronik": ["ElektroJaya", "GadgetHub ID", "TechMart Official", "Sinergi Digital"],
    "Fashion": ["FashionHub ID", "UrbanStyle", "Rumah Mode", "Threadline Store"],
    "Skincare": ["GlowCare Official", "SkinLab ID", "HappySkin Store", "Dermabeauty"],
    "Rumah Tangga": ["RumahNyaman", "DapurKita", "HomeLiving ID", "Praktis Store"],
}

CITIES = ["Jakarta", "Bandung", "Surabaya", "Medan", "Yogyakarta", "Makassar", "Tangerang", "Semarang"]
DAYS = list(range(2, 16))
FAST_DAYS = [1, 2, 3, 4]
STATUSES = [
    "dalam perjalanan",
    "diterima di gudang transit",
    "menunggu pickup kurir",
    "tidak ada update",
    "dalam proses sortir",
]

CLOSINGS = [
    "Kecewa banget.",
    "Bintang 1 untuk pengalaman ini.",
    "Tolong diperbaiki pelayanannya.",
    "Mau refund tapi prosesnya ribet.",
    "Semoga ada solusi cepat.",
    "Kapok belanja di sini.",
    "Sayang banget padahal produknya bagus.",
    "Gak worth it sama sekali.",
    "Lain kali mikir dua kali.",
    "Admin tolong respon dong.",
    "Saya tunggu tindak lanjutnya.",
    "Ini pengalaman belanja terburuk saya.",
    "Padahal review lain bagus, kok saya apes.",
    "Semoga ke depannya lebih baik.",
    "Bintang 1 dulu biar dibaca.",
    "Mohon jangan diulangi ke pembeli lain.",
    "Sumpah bikin kesel.",
    "Gak nyangka separah ini.",
]

PREFIXES = [
    "Jujurly",
    "Serius deh",
    "Duh",
    "Gak nyangka",
    "Pertama kali beli langsung",
    "Awalnya excited",
    "Sebagai pelanggan lama",
    "Niatnya mau",
    "Jujur saya",
    "Sumpah",
]

DETAILS: dict[str, list[str]] = {
    "Elektronik": [
        "mati total dan tidak mau menyala",
        "baterainya cepat habis, cuma tahan dua jam",
        "layarnya bergaris dan sentuhan tidak responsif",
        "suaranya pecah di volume tinggi",
        "koneksi bluetooth sering putus",
        "tombol power-nya macet",
        "charging lambat dan kabel cepat panas",
        "tidak mau charging sama sekali",
    ],
    "Fashion": [
        "ukurannya lebih kecil dari size chart",
        "jahitannya berantakan dan ada benang keluar",
        "bahannya tipis banget sampai transparan",
        "warnanya beda jauh dari foto",
        "kancingnya lepas baru dipakai sekali",
        "resletingnya macet",
        "jahitan bagian ketiak sobek",
        "bahannya bau apek dan bikin gatal",
    ],
    "Skincare": [
        "teksturnya menggumpal dan baunya aneh",
        "bikin kulit perih dan memerah",
        "memicu breakout parah di pipi",
        "botolnya tidak tersegel rapat",
        "produknya sudah kedaluwarsa",
        "bikin kering dan mengelupas",
        "tidak cocok, muncul bruntusan",
        "warnanya berubah padahal baru dibuka",
    ],
    "Rumah Tangga": [
        "patah di bagian engsel",
        "tidak menempel kuat di dinding",
        "bahan plastiknya getas dan mudah retak",
        "tidak berfungsi setelah dipasang",
        "ukurannya tidak sesuai deskripsi",
        "warnanya pudar setelah dicuci",
        "komponennya kurang satu",
        "bocor saat dipakai",
    ],
}

PACKAGING_DETAILS = [
    "dusnya penyok di semua sisi",
    "botolnya bocor dan isinya tinggal setengah",
    "kemasan tersegel rapat tapi dus luar hancur",
    "produk tergores karena tanpa bubble wrap",
    "wadahnya retak dan tumpah",
    "kardus terbuka dan isi berantakan",
    "tutup produk lepas",
    "box penyok dan segel rusak",
]

SERVICE_DETAILS = [
    "diminta kirim video berkali-kali",
    "disuruh menghubungi ekspedisi sendiri",
    "tidak ada tanggung jawab sama sekali",
    "diblokir setelah komplain",
    "jawabannya template dan tidak membantu",
]

PRICE_DETAILS = [
    "syaratnya berubah-ubah",
    "diskonnya cuma dua ribu",
    "harga coret tidak sesuai",
    "biaya tambahan tidak dijelaskan di awal",
]

PRAISE: dict[str, list[str]] = {
    "Elektronik": [
        "suara jernih, baterai tahan lama",
        "koneksi stabil dan mudah dipakai",
        "build quality kokoh",
        "fitur lengkap sesuai harga",
        "charging cepat dan tidak panas",
    ],
    "Fashion": [
        "bahannya adem dan jahitan rapi",
        "ukuran sesuai size chart",
        "warna sama seperti foto",
        "nyaman dipakai seharian",
        "jahitan kuat dan tidak transparan",
    ],
    "Skincare": [
        "teksturnya ringan dan cepat meresap",
        "kulit terasa lebih lembap",
        "tidak bikin breakout",
        "wanginya lembut",
        "cocok di kulit sensitif",
    ],
    "Rumah Tangga": [
        "kokoh dan mudah dipasang",
        "bahan tebal dan rapi",
        "fungsinya sesuai kebutuhan",
        "hemat tempat",
        "mudah dibersihkan",
    ],
}

NEGATIVE_TEMPLATES: dict[str, list[str]] = {
    "Logistik & Pengiriman": [
        "Pesanan {product} sudah {days} hari belum sampai juga. Resi cuma bilang '{status}', padahal estimasi awalnya {fast} hari. {closing}",
        "Pengiriman {product} lama banget, baru tiba setelah {days} hari. Awalnya butuh buat acara, jadi kelewat. {closing}",
        "Kurir tidak pernah menghubungi, paket malah dinyatakan diterima padahal belum sampai ke rumah. {closing}",
        "Paket saya nyangkut di transit dari tanggal {date_short} sampai sekarang. Admin cuma bilang ditunggu. {closing}",
        "Alamat pengiriman salah, paket dikirim ke kota lain. Sudah hubungi kurir tapi tidak ada solusi. {closing}",
        "Ongkir mahal tapi pengiriman paling lambat. {days} hari baru sampai, itu juga harus bolak-balik konfirmasi. {closing}",
        "Pesanan belum dikirim padahal status sudah siap kirim dari {days} hari lalu. {closing}",
        "Sudah {days} hari paket belum ada update resi. Jadi tidak bisa dipakai pas weekend. {closing}",
        "Estimasi pengiriman dua hari, kenyataannya {days} hari. Kemasan oke tapi keterlambatan bikin kecewa. {closing}",
        "Paket saya hilang di ekspedisi, tapi penjual cuma menyuruh menunggu. {closing}",
        "Pesanan diantar ke alamat lama padahal sudah diubah. Kurir bilang salah input. {closing}",
        "Pengiriman dari gudang lama sekali, belum diproses {days} hari. {closing}",
        "{product} sudah sampai kota tujuan tapi tidak diantar ke rumah, disuruh ambil sendiri di agen. {closing}",
        "Kurir mengantar malam sekali tanpa konfirmasi, paket ditaruh di pagar dan sempat kehujanan. {closing}",
    ],
    "Kualitas Produk": [
        "{product} yang datang {detail}. {closing}",
        "Baru dipakai {days} hari, {product} sudah {detail}. {closing}",
        "Kualitas {product} jauh dari ekspektasi, {detail}. {closing}",
        "{product} tidak sesuai deskripsi, {detail}. {closing}",
        "Sayang banget, {product} {detail} padahal harga lumayan. {closing}",
        "Awalnya oke, tapi setelah {days} hari {product} {detail}. {closing}",
        "Bahan {product} {detail}, tidak worth it untuk harga segini. {closing}",
        "Saya dapat unit {product} yang {detail}. Sudah lapor tapi diminta foto berkali-kali. {closing}",
        "Produk {product} terlihat {detail}. {closing}",
        "{product} langsung {detail} begitu dibuka. Kualitasnya jauh dari ekspektasi. {closing}",
        "Sudah coba pakai sesuai petunjuk, tapi {product} tetap {detail}. {closing}",
        "Ini bukan kualitas yang saya bayar. {product} {detail}. {closing}",
    ],
    "Kemasan & Kerusakan": [
        "Packing {product} asal-asalan, {pack_detail}. {closing}",
        "Paket {product} datang dalam kondisi {pack_detail}. {closing}",
        "Kemasan {product} {pack_detail}, padahal isinya barang mudah pecah. {closing}",
        "Dus {product} penyok parah dan segel sudah lepas. {closing}",
        "Bubble wrap cuma satu lapis, jadi {pack_detail}. {closing}",
        "Paket {product} tumpah di dalam kardus, {pack_detail}. {closing}",
        "Kardusnya basah dan remuk waktu diterima, {pack_detail}. {closing}",
        "Penjual cuma pakai plastik biasa tanpa pelindung, akhirnya {pack_detail}. {closing}",
        "Segel {product} sudah terbuka saat sampai, {pack_detail}. {closing}",
        "Isi paket kurang, {pack_detail}. {closing}",
        "Packing minim banget, {pack_detail}. {closing}",
        "Barang {product} rusak saat pengiriman karena kemasan tidak aman. {closing}",
    ],
    "Layanan Pelanggan": [
        "Sudah chat admin {n} kali tapi tidak dibalas sama sekali. {closing}",
        "Layanan pelanggan {seller} lambat banget, respons baru datang setelah {days} hari. {closing}",
        "Admin {seller} cuek dan judes waktu saya komplain. {closing}",
        "Minta pengembalian dana malah diabaikan, {service_detail}. {closing}",
        "Klaim garansi {product} dipersulit, {service_detail}. {closing}",
        "Penjual responsif saat mau beli, tapi setelah barang bermasalah langsung diam. {closing}",
        "Saya diarahkan ke banyak admin, ujung-ujungnya tidak ada solusi. {closing}",
        "Komplain saya ditolak tanpa alasan jelas, {service_detail}. {closing}",
        "Admin bilang akan follow up tapi sampai sekarang tidak ada kabar. {closing}",
        "Chat saya cuma dibaca tanpa dibalas, {service_detail}. {closing}",
        "Layanan after sales {seller} mengecewakan, {service_detail}. {closing}",
        "Seller tidak ramah dan terkesan menyalahkan pembeli. {closing}",
    ],
    "Harga & Promo": [
        "Harga {product} naik mendadak pas mau checkout. {closing}",
        "Voucher diskon tidak bisa dipakai padahal masih berlaku. {closing}",
        "Promo yang diiklankan ternyata cuma gimmick, {price_detail}. {closing}",
        "Ongkir dan biaya tambahan bikin total jauh lebih mahal dari perkiraan. {closing}",
        "Harga di aplikasi beda dengan yang tertulis di halaman produk. {closing}",
        "Cashback tidak masuk padahal sudah belanja sesuai syarat. {closing}",
        "Produk {product} kemahalan dibanding toko lain, kualitasnya biasa aja. {closing}",
        "Diskon 50 persen ternyata harga awalnya sudah dinaikkan dulu. {closing}",
        "Biaya penanganan tiba-tiba muncul di checkout. {closing}",
        "Saya beli kemarin, hari ini harganya turun jauh. Tidak ada perlindungan harga. {closing}",
        "Promo gratis ongkir ternyata tidak berlaku untuk produk ini, {price_detail}. {closing}",
        "Harga berubah-ubah dan promo tidak transparan, {price_detail}. {closing}",
    ],
}

POSITIVE_TEMPLATES = [
    "{product} sudah sampai dengan selamat, packing rapi pakai bubble wrap. Kualitas {praise}. Recommended seller!",
    "Barang {product} original, segel utuh, dan pengiriman cuma {fast} hari. {praise}. Puas banget!",
    "Awalnya ragu beli online, ternyata {product} sesuai deskripsi. {praise}. Worth it!",
    "Seller responsif dan ramah, {product} dikirim cepat. {praise}. Pasti repeat order.",
    "Harga {product} masuk akal untuk kualitas segini. {praise}. Mantap!",
    "{product} sampai lebih cepat dari estimasi. Packing aman, produk berfungsi normal. {praise}.",
    "Sudah pemakaian {days} hari dan {product} masih awet. {praise}. Puas!",
    "Beli {product} untuk hadiah, kualitasnya bagus dan kemasannya cantik. {praise}.",
    "{product} cocok banget, sesuai ekspektasi dan foto. {praise}. Terima kasih seller!",
    "Pengiriman cepat, {product} aman, dan bonusnya bikin senang. {praise}.",
    "Ini pembelian kedua saya, kualitas {product} konsisten. {praise}. Recommended!",
    "{product} datang lengkap dan berfungsi baik. CS juga fast respon. {praise}.",
    "Packing tebal pakai bubble wrap, {product} tidak lecet sama sekali. {praise}. Top!",
    "Nggak nyangka kualitas {product} sebaik ini. {praise}. Harga ramah kantong.",
    "Pengiriman dari {city} ke {city2} cuma {fast} hari. {product} sesuai deskripsi. {praise}.",
]

# Terse factual reviews. Real e-commerce users often leave descriptions like
# these when they have no strong opinion; the sentiment model reliably reads
# them as neutral, which keeps the neutral class populated and realistic.
_NEUTRAL_COMMON: list[str] = [
    "Barang {product} berwarna hitam.",
    "Ukuran {product} 30 cm.",
    "{product} dikemas dalam dus karton.",
    "Saya memesan {product} varian warna hitam.",
    "Pengiriman {product} dilakukan oleh kurir JNE.",
    "Isi paket {product} dua buah.",
    "Berat {product} 500 gram.",
    "Buku panduan {product} ada di dalam dus.",
    "Paket {product} dibungkus bubble wrap.",
    "{product} memiliki tiga pilihan warna.",
    "Pesanan {product} dibuat tanggal 12.",
    "Kemasan {product} berwarna putih.",
    "Jumlah {product} yang dikirim satu unit.",
]

NEUTRAL_TEMPLATES: dict[str, list[str]] = {
    "Elektronik": _NEUTRAL_COMMON
    + [
        "{product} memakai baterai AAA.",
        "{product} dilengkapi kabel USB.",
        "{product} berfungsi sesuai keterangan di kemasan.",
        "{product} memiliki tombol daya di sisi kanan.",
    ],
    "Fashion": _NEUTRAL_COMMON
    + [
        "{product} menggunakan bahan katun.",
        "Saya memesan {product} ukuran L.",
        "{product} tersedia dalam ukuran M dan L.",
        "{product} dikemas dalam plastik bening.",
    ],
    "Skincare": _NEUTRAL_COMMON
    + [
        "{product} berisi 100 ml.",
        "{product} memiliki tekstur gel.",
        "{product} dikemas dalam botol plastik.",
        "{product} disarankan dipakai dua kali sehari.",
    ],
    "Rumah Tangga": _NEUTRAL_COMMON
    + [
        "{product} terdiri dari dua bagian.",
        "{product} terbuat dari plastik.",
        "{product} berukuran 20 x 30 cm.",
        "{product} dikemas dengan dimensi 20 x 30 cm.",
    ],
}

# Mixed 3-star reviews: valid natural language but sentiment is genuinely
# ambiguous, so the model output may land on either side. They add variety
# without pretending that every 3-star review is purely factual.
MIXED_TEMPLATES = [
    "{product} sesuai deskripsi, tapi pengiriman agak lama {days} hari. Packing standar aja.",
    "Produk {product} oke, cuma warnanya sedikit beda dari foto. Masih bisa dipakai.",
    "Lumayan, harga sesuai kualitas. Pengiriman standar, tidak ada masalah berarti.",
    "{product} berfungsi normal. Kemasan sedikit penyok tapi isinya aman.",
    "Barang sampai dengan lengkap. Kualitas biasa saja, tidak istimewa tapi tidak mengecewakan.",
    "Sudah dicoba {days} hari, hasilnya standar. Mungkin butuh waktu lebih lama.",
    "Pengiriman cepat, tapi ukuran {product} lebih kecil dari perkiraan.",
    "Produk {product} sesuai, hanya saja dusnya penyok. Untuk harga segini lumayan.",
    "Admin responsif saat ditanya, pengiriman cukup lama. Produk sesuai deskripsi.",
    "Beli pas promo, jadi harga oke. Kualitas {product} standar, tidak ada kejutan.",
    "Barang {product} datang hari ini. Belum dicoba lama, semoga awet.",
    "Packing cukup aman. {product} sesuai pesanan, pengiriman tidak terlalu cepat.",
]

COMPLAINT_WEIGHTS_RECENT = {
    "Logistik & Pengiriman": 0.40,
    "Kualitas Produk": 0.21,
    "Kemasan & Kerusakan": 0.16,
    "Layanan Pelanggan": 0.13,
    "Harga & Promo": 0.10,
}
COMPLAINT_WEIGHTS_OLDER = {
    "Logistik & Pengiriman": 0.24,
    "Kualitas Produk": 0.26,
    "Kemasan & Kerusakan": 0.17,
    "Layanan Pelanggan": 0.18,
    "Harga & Promo": 0.15,
}


def _pick_weighted(rng: np.random.Generator, weights: dict[str, float]) -> str:
    keys = list(weights)
    probabilities = np.array([weights[key] for key in keys], dtype=float)
    probabilities = probabilities / probabilities.sum()
    return str(rng.choice(keys, p=probabilities))


def _rating_distribution(is_recent: bool) -> dict[int, float]:
    if is_recent:
        return {1: 0.20, 2: 0.10, 3: 0.10, 4: 0.19, 5: 0.41}
    return {1: 0.14, 2: 0.09, 3: 0.12, 4: 0.21, 5: 0.44}


def generate_synthetic_reviews(
    count: int = DEFAULT_SYNTHETIC_COUNT, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Create a realistic, varied Indonesian e-commerce review dataset.

    The generator intentionally simulates a mild recent increase in delivery
    complaints so the dashboard tells a coherent business story (rising
    negative rate driven by logistics), while remaining fully synthetic.
    """
    rng = np.random.default_rng(seed)
    today = pd.Timestamp.today().normalize()

    # More weight on recent days: creates a gentle volume uptrend.
    day_weights = np.array([1.0 + 0.40 * (1 - day / 89) for day in range(90)])
    day_weights = day_weights / day_weights.sum()
    days_ago = rng.choice(np.arange(90), size=count, p=day_weights)

    # Ensure at least a handful of reviews on the most recent days.
    days_ago[:5] = np.arange(5)

    category_weights = {
        "Elektronik": 0.28,
        "Fashion": 0.27,
        "Skincare": 0.24,
        "Rumah Tangga": 0.21,
    }

    records: list[dict] = []
    for index in range(count):
        age = int(days_ago[index])
        is_recent = age < 30
        review_date = today - pd.Timedelta(days=age)
        category = _pick_weighted(rng, category_weights)
        product = str(rng.choice(PRODUCTS[category]))
        seller = str(rng.choice(SELLERS[category]))

        ratings = _rating_distribution(is_recent)
        rating = int(rng.choice(list(ratings), p=list(ratings.values())))

        slots = {
            "product": product,
            "seller": seller,
            "city": str(rng.choice(CITIES)),
            "city2": str(rng.choice(CITIES)),
            "days": int(rng.choice(DAYS)),
            "fast": int(rng.choice(FAST_DAYS)),
            "n": int(rng.integers(2, 6)),
            "status": str(rng.choice(STATUSES)),
            "date_short": (review_date - pd.Timedelta(days=int(rng.integers(2, 9)))).strftime("%d/%m"),
            "detail": str(rng.choice(DETAILS[category])),
            "pack_detail": str(rng.choice(PACKAGING_DETAILS)),
            "service_detail": str(rng.choice(SERVICE_DETAILS)),
            "price_detail": str(rng.choice(PRICE_DETAILS)),
            "praise": str(rng.choice(PRAISE[category])),
            "closing": str(rng.choice(CLOSINGS)),
        }

        decorate = True
        if rating <= 2:
            weights = COMPLAINT_WEIGHTS_RECENT if is_recent else COMPLAINT_WEIGHTS_OLDER
            complaint = _pick_weighted(rng, weights)
            template = str(rng.choice(NEGATIVE_TEMPLATES[complaint]))
            text = template.format(**slots)
        elif rating == 3:
            # Mostly terse factual reviews (model-neutral) plus a few genuinely
            # mixed reviews where the model may disagree with the star rating.
            if rng.random() < 0.70:
                text = str(rng.choice(NEUTRAL_TEMPLATES[category])).format(**slots)
                decorate = False
            else:
                text = str(rng.choice(MIXED_TEMPLATES)).format(**slots)
        else:
            text = str(rng.choice(POSITIVE_TEMPLATES)).format(**slots)

        # Add natural variability without changing the meaning. Factual neutral
        # reviews stay plain: interjections would flip their sentiment.
        if decorate and rng.random() < 0.22:
            text = f"{rng.choice(PREFIXES)} {text[0].lower()}{text[1:]}"
        if decorate and rng.random() < 0.12:
            text = f"{text} {rng.choice(CITIES)}."
        if rng.random() < 0.08:
            text = text.replace("tidak", "gak").replace("sudah", "udh")

        records.append(
            {
                "review_uid": f"VOC-{index + 1:05d}",
                "review_date": review_date.strftime("%Y-%m-%d"),
                "category": category,
                "product_name": product,
                "rating": rating,
                "review_text": text,
                "source": "synthetic",
            }
        )

    frame = pd.DataFrame.from_records(records)
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ===========================================================================
# 2. Input loading / validation
# ===========================================================================
COLUMN_ALIASES: dict[str, list[str]] = {
    "review_text": [
        "review_text", "text", "review", "review_content", "content", "ulasan",
        "komentar", "isi_ulasan", "review_body", "body",
    ],
    "rating": ["rating", "score", "stars", "star", "bintang", "nilai", "rate"],
    "review_date": [
        "review_date", "date", "tanggal", "created_at", "review_time", "waktu",
        "timestamp", "order_date",
    ],
    "category": ["category", "kategori", "product_category", "kategori_produk", "vertical"],
    "product_name": [
        "product_name", "product", "produk", "nama_produk", "item", "item_name",
    ],
    "review_uid": ["review_uid", "id", "review_id", "order_id", "kode_ulasan"],
}


def _find_column(frame: pd.DataFrame, target: str) -> str | None:
    normalised = {str(column).strip().lower().lstrip("\ufeff"): column for column in frame.columns}
    for alias in COLUMN_ALIASES[target]:
        if alias in normalised:
            return str(normalised[alias])
    return None


def normalise_input_dataframe(
    frame: pd.DataFrame, source_name: str = "uploaded"
) -> pd.DataFrame:
    """Map arbitrary CSV columns to the canonical review schema.

    Raises ``ValueError`` with an actionable message when no text column exists.
    """
    if frame is None or frame.empty:
        raise ValueError("Dataset kosong. Pastikan file CSV berisi minimal satu ulasan.")

    text_column = _find_column(frame, "review_text")
    if text_column is None:
        readable = ", ".join(str(column) for column in frame.columns[:12])
        raise ValueError(
            "Kolom teks ulasan tidak ditemukan. Wajib ada salah satu kolom: "
            "review_text, text, review, ulasan, komentar. Kolom terbaca: " + readable
        )

    rating_column = _find_column(frame, "rating")
    date_column = _find_column(frame, "review_date")
    category_column = _find_column(frame, "category")
    product_column = _find_column(frame, "product_name")
    uid_column = _find_column(frame, "review_uid")

    output = pd.DataFrame()
    output["original_text"] = frame[text_column].astype(str).str.strip()
    output["original_text"] = output["original_text"].mask(
        output["original_text"].str.lower().isin({"nan", "none", "null", "nat"}), ""
    )
    output["rating"] = (
        pd.to_numeric(frame[rating_column], errors="coerce") if rating_column else np.nan
    )
    output["rating"] = output["rating"].clip(lower=1, upper=5)
    output["category"] = (
        frame[category_column].astype(str).str.strip().replace({"nan": "Lainnya"})
        if category_column
        else "Lainnya"
    )
    output["category"] = output["category"].replace({"": "Lainnya"}).fillna("Lainnya")
    output["product_name"] = (
        frame[product_column].astype(str).str.strip().replace({"nan": "Produk"})
        if product_column
        else "Produk"
    )
    output["product_name"] = output["product_name"].replace({"": "Produk"}).fillna("Produk")

    if date_column:
        raw_dates = frame[date_column].astype(str).str.strip()
        parsed = pd.to_datetime(raw_dates, errors="coerce", format="ISO8601")
        if parsed.isna().any():
            fallback = pd.to_datetime(raw_dates, errors="coerce", dayfirst=True)
            parsed = parsed.fillna(fallback)
        output["review_date"] = parsed.dt.strftime("%Y-%m-%d")
    else:
        output["review_date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    output["review_date"] = output["review_date"].fillna(
        pd.Timestamp.today().strftime("%Y-%m-%d")
    )

    if uid_column:
        output["review_uid"] = frame[uid_column].astype(str)
    else:
        output["review_uid"] = [f"UPL-{i + 1:06d}" for i in range(len(frame))]

    output["review_uid"] = output["review_uid"].fillna("").astype(str).str.strip()
    duplicate_mask = output["review_uid"].eq("") | output["review_uid"].duplicated(keep="first")
    if duplicate_mask.any():
        used = set(output.loc[~duplicate_mask, "review_uid"])
        for position in np.flatnonzero(duplicate_mask):
            candidate = f"UPL-{position + 1:06d}"
            while candidate in used:
                candidate = f"{candidate}X"
            output.iat[position, output.columns.get_loc("review_uid")] = candidate
            used.add(candidate)

    output["source"] = source_name
    output = output[output["original_text"].str.len() > 0].copy()
    if output.empty:
        raise ValueError("Semua baris ulasan kosong setelah validasi teks.")
    return output


def read_csv_flexible(source) -> pd.DataFrame:
    """Read a CSV with encoding and delimiter fallbacks."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        for separator in (None, ",", ";"):
            try:
                frame = pd.read_csv(
                    source,
                    encoding=encoding,
                    sep=separator,
                    engine="python" if separator is None else "c",
                    on_bad_lines="skip",
                )
                if not frame.empty:
                    return frame
            except Exception as exc:  # try the next combination
                last_error = exc
                if hasattr(source, "seek"):
                    source.seek(0)
    raise ValueError(f"File CSV tidak dapat dibaca: {last_error}")


# ===========================================================================
# 3. Enrichment & persistence
# ===========================================================================
def enrich_reviews(
    frame: pd.DataFrame,
    engine: SentimentEngine,
    batch_size: int = INFERENCE_BATCH_SIZE,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run cleaning, sentiment inference and complaint classification."""
    data = frame.copy()
    data["original_text"] = data["original_text"].astype(str).str.strip()
    data = data[data["original_text"].str.len() > 0].copy()

    cleaned = data["original_text"].map(clean_text)
    normalised = cleaned.map(normalize_slang)
    data["clean_text"] = cleaned
    data["normalized_text"] = normalised

    total = len(data)
    logger.info("Running sentiment inference on %s reviews (%s)...", total, engine.backend_label)

    def on_progress(done: int, count: int) -> None:
        if show_progress and (done == count or done % max(batch_size * 4, 1) == 0):
            logger.info("  inference %s/%s", done, count)

    predictions = engine.predict_batch(
        data["original_text"].tolist(), batch_size=batch_size, progress_callback=on_progress
    )
    data["sentiment"] = [item["sentiment"] for item in predictions]
    data["confidence_score"] = [item["confidence_score"] for item in predictions]
    data["p_positive"] = [item["probabilities"].get("positive", 0.0) for item in predictions]
    data["p_neutral"] = [item["probabilities"].get("neutral", 0.0) for item in predictions]
    data["p_negative"] = [item["probabilities"].get("negative", 0.0) for item in predictions]

    complaint_rows = [
        detect_complaint_category(text, sentiment)
        for text, sentiment in zip(data["normalized_text"], data["sentiment"])
    ]
    data["complaint_category"] = [row[0] for row in complaint_rows]
    data["matched_keywords"] = [", ".join(row[1]) for row in complaint_rows]

    data["model_name"] = engine.model_name if engine.is_transformer else "lexicon-fallback"
    data["processed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    ordered = [
        "review_uid", "review_date", "category", "product_name", "rating",
        "original_text", "clean_text", "normalized_text", "sentiment",
        "confidence_score", "p_positive", "p_neutral", "p_negative",
        "complaint_category", "matched_keywords", "source", "model_name",
        "processed_at",
    ]
    for column in ordered:
        if column not in data.columns:
            data[column] = None
    return data[ordered].reset_index(drop=True)


SCHEMA_SQL = """
DROP TABLE IF EXISTS processed_reviews;
CREATE TABLE processed_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    review_uid TEXT UNIQUE NOT NULL,
    review_date TEXT NOT NULL,
    category TEXT NOT NULL,
    product_name TEXT,
    rating REAL,
    original_text TEXT NOT NULL,
    clean_text TEXT NOT NULL,
    normalized_text TEXT,
    sentiment TEXT NOT NULL CHECK (sentiment IN ('positive', 'neutral', 'negative')),
    confidence_score REAL NOT NULL,
    p_positive REAL,
    p_neutral REAL,
    p_negative REAL,
    complaint_category TEXT NOT NULL,
    matched_keywords TEXT,
    source TEXT,
    model_name TEXT,
    processed_at TEXT
);
CREATE INDEX idx_reviews_date ON processed_reviews(review_date);
CREATE INDEX idx_reviews_category ON processed_reviews(category);
CREATE INDEX idx_reviews_sentiment ON processed_reviews(sentiment);
CREATE INDEX idx_reviews_complaint ON processed_reviews(complaint_category);

DROP TABLE IF EXISTS negative_ngrams;
CREATE TABLE negative_ngrams (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ngram TEXT NOT NULL,
    n_words INTEGER NOT NULL,
    frequency INTEGER NOT NULL,
    score REAL NOT NULL,
    rank INTEGER NOT NULL
);
CREATE INDEX idx_ngrams_rank ON negative_ngrams(rank);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    source TEXT,
    model_name TEXT,
    inference_backend TEXT,
    total_reviews INTEGER,
    positive INTEGER,
    neutral INTEGER,
    negative INTEGER,
    avg_rating REAL,
    negative_rate REAL,
    duration_seconds REAL,
    db_path TEXT
);
"""


def write_to_sqlite(
    data: pd.DataFrame,
    ngrams: pd.DataFrame,
    engine: SentimentEngine,
    source: str,
    duration_seconds: float,
    db_path: str | Path = DB_PATH,
) -> None:
    """Replace the analytics tables and append a pipeline run record."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    export = data.copy()
    export = export.where(pd.notna(export), None)
    export["review_date"] = pd.to_datetime(export["review_date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )

    counts = export["sentiment"].value_counts()
    total = len(export)
    metadata = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "model_name": engine.model_name if engine.is_transformer else "lexicon-fallback",
        "inference_backend": engine.backend,
        "total_reviews": int(total),
        "positive": int(counts.get("positive", 0)),
        "neutral": int(counts.get("neutral", 0)),
        "negative": int(counts.get("negative", 0)),
        "avg_rating": round(float(pd.to_numeric(export["rating"], errors="coerce").mean()), 3),
        "negative_rate": round(float(counts.get("negative", 0) / total * 100), 2) if total else 0.0,
        "duration_seconds": round(duration_seconds, 2),
        "db_path": str(path),
    }

    connection = sqlite3.connect(str(path), timeout=30)
    try:
        connection.executescript(SCHEMA_SQL)
        export.to_sql("processed_reviews", connection, if_exists="append", index=False)
        if not ngrams.empty:
            ngrams.to_sql("negative_ngrams", connection, if_exists="append", index=False)
        pd.DataFrame([metadata]).to_sql("pipeline_runs", connection, if_exists="append", index=False)
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        connection.commit()
    finally:
        connection.close()


# ===========================================================================
# 4. Orchestration & CLI
# ===========================================================================
def run_pipeline(
    input_path: str | Path | None = None,
    db_path: str | Path = DB_PATH,
    synthetic_count: int = DEFAULT_SYNTHETIC_COUNT,
    batch_size: int = INFERENCE_BATCH_SIZE,
    limit: int | None = None,
    seed: int = RANDOM_SEED,
    model_name: str = MODEL_NAME,
    write_sample: bool = True,
) -> pd.DataFrame:
    """Execute the full pipeline and return the enriched review table."""
    started = time.perf_counter()

    if input_path:
        source = str(input_path)
        logger.info("Reading input dataset: %s", source)
        raw = read_csv_flexible(input_path)
        raw = normalise_input_dataframe(raw, source_name=Path(input_path).stem)
    else:
        source = "synthetic"
        logger.info("No input supplied. Generating %s synthetic reviews...", synthetic_count)
        raw = generate_synthetic_reviews(count=synthetic_count, seed=seed)
        if write_sample:
            SAMPLE_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
            raw.to_csv(SAMPLE_CSV_PATH, index=False, encoding="utf-8-sig")
            logger.info("Sample dataset written to %s", SAMPLE_CSV_PATH)
        raw = normalise_input_dataframe(raw, source_name="synthetic")

    if limit:
        raw = raw.head(limit).copy()
        logger.info("Limiting dataset to %s rows.", limit)

    engine = SentimentEngine(model_name=model_name)
    data = enrich_reviews(raw, engine=engine, batch_size=batch_size)

    # Root-cause mining focuses on unambiguous complaints (1-2 stars as well
    # as negative model output) so mixed 3-star reviews cannot pollute topics.
    negative_mask = data["sentiment"].eq("negative")
    strict_mask = negative_mask & data["rating"].le(2)
    if strict_mask.sum() >= 5:
        negative_texts = data.loc[strict_mask, "clean_text"].tolist()
    else:
        negative_texts = data.loc[negative_mask, "clean_text"].tolist()
    ngrams = extract_negative_ngrams(negative_texts, top_n=25)
    logger.info("Extracted %s negative n-grams from %s reviews.", len(ngrams), len(negative_texts))

    duration = time.perf_counter() - started
    write_to_sqlite(data, ngrams, engine, source, duration, db_path)

    # Human friendly console summary.
    sentiment_counts = data["sentiment"].value_counts()
    complaint_counts = (
        data.loc[data["sentiment"] == "negative", "complaint_category"]
        .value_counts()
        .head(6)
    )
    summary = pd.DataFrame(
        {
            "metric": [
                "Total reviews", "Positive", "Neutral", "Negative",
                "Negative rate", "Average rating", "Inference backend",
                "Database", "Duration",
            ],
            "value": [
                len(data),
                int(sentiment_counts.get("positive", 0)),
                int(sentiment_counts.get("neutral", 0)),
                int(sentiment_counts.get("negative", 0)),
                f"{sentiment_counts.get('negative', 0) / max(len(data), 1) * 100:.1f}%",
                f"{pd.to_numeric(data['rating'], errors='coerce').mean():.2f}",
                engine.backend_label,
                str(db_path),
                f"{duration:.1f}s",
            ],
        }
    )
    logger.info("Pipeline finished.\n%s", summary.to_string(index=False))
    if not complaint_counts.empty:
        logger.info(
            "Top complaint categories:\n%s",
            complaint_counts.to_string(),
        )
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VoC ETL, IndoRoBERTa inference and SQLite analytics pipeline."
    )
    parser.add_argument("--input", type=str, default=None, help="Path to a raw review CSV.")
    parser.add_argument("--db", type=str, default=str(DB_PATH), help="Output SQLite database.")
    parser.add_argument(
        "--synthetic-count", type=int, default=DEFAULT_SYNTHETIC_COUNT,
        help="Number of synthetic reviews when --input is omitted.",
    )
    parser.add_argument("--batch-size", type=int, default=INFERENCE_BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N rows.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument(
        "--no-sample", action="store_true", help="Do not overwrite data/sample_reviews.csv."
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy_logger in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    args = build_parser().parse_args()
    run_pipeline(
        input_path=args.input,
        db_path=args.db,
        synthetic_count=args.synthetic_count,
        batch_size=args.batch_size,
        limit=args.limit,
        seed=args.seed,
        model_name=args.model,
        write_sample=not args.no_sample,
    )


if __name__ == "__main__":
    main()
