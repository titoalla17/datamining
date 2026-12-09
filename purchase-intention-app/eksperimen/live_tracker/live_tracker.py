"""
live_tracker.py
Deteksi intensi pembelian dari sesi penjelajahan NYATA di Shopee / Tokopedia.

Ekstensi browser (folder browser_extension/) merekam setiap halaman yang dibuka
beserta lama halaman itu aktif di layar, lalu mengirimkannya ke Flask
(/api/live/track). Modul ini mengubah rekaman tersebut menjadi 17 fitur yang
SAMA dengan dataset UCI "Online Shoppers Purchasing Intention", sehingga model
Random Forest yang sudah dilatih bisa langsung dipakai.

Cara setiap fitur dihitung (pendekatan Google Analytics, sama seperti dataset):
- Administrative / Informational / ProductRelated (+ _Duration)
    URL diklasifikasikan menjadi jenis halaman (beranda, pencarian, produk,
    keranjang, checkout, akun, bantuan, ...). Setiap jenis masuk salah satu dari
    tiga kategori dataset. Durasi = waktu halaman aktif di layar (detik).
- BounceRates, ExitRates, PageValues
    Di GA ketiganya adalah statistik per HALAMAN yang dihitung dari semua
    pengunjung, lalu dirata-rata untuk halaman yang dibuka dalam sesi.
    Di sini statistik dihitung per jenis halaman dari semua sesi live yang
    sudah selesai (data/page_stats.json). Selama datanya masih sedikit, nilai
    dicampur dengan nilai awal (prior) yang ditetapkan di PAGE_TYPES.
    -> Semakin banyak sesi nyata yang direkam, statistik ini semakin "belajar".
- SpecialDay   kedekatan tanggal dengan hari belanja besar (12.12, Lebaran, ...)
- Month, Weekend  dari tanggal sesi dimulai
- VisitorType  New_Visitor / Returning_Visitor (ekstensi mengingat kunjungan)
- OperatingSystems, Browser, TrafficType  dari User-Agent dan referrer.
    Kode di dataset UCI dianonimkan, jadi pemetaan di sini adalah ASUMSI
    (kode paling sering dipasangkan dengan OS/browser/sumber paling umum).
- Region  dataset tidak menjelaskan arti kodenya -> memakai DEFAULT_REGION.

Sesi yang sampai ke halaman pembayaran berhasil / terima kasih diberi label
Revenue = 1. Sesi yang selesai (tidak aktif 30 menit atau diakhiri dari popup)
disimpan ke data/live_sessions.csv dengan format kolom seperti dataset,
sehingga bisa dipakai melatih ulang model: python train_model.py --with-live
"""
import csv
import json
import os
import re
import threading
import time
from datetime import date, datetime
from urllib.parse import parse_qs, urlparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SESSIONS_PATH = os.path.join(DATA_DIR, "live_sessions.json")
STATS_PATH = os.path.join(DATA_DIR, "page_stats.json")
EXPORT_CSV = os.path.join(DATA_DIR, "live_sessions.csv")

SESSION_TIMEOUT_S = 30 * 60      # definisi sesi Google Analytics: 30 menit tidak aktif
MAX_PAGE_SECONDS = 30 * 60       # durasi satu halaman dibatasi agar tab terlupa tidak merusak data
MAX_PAGEVIEWS = 500
MAX_STORED_SESSIONS = 300
PRIOR_WEIGHT = 20                # bobot prior = setara 20 pengamatan
TRANSACTION_VALUE = 250.0        # "nilai" satu transaksi untuk PageValues (skala dataset, maks ±360)
DEFAULT_REGION = "1"             # kode region paling sering di dataset

ADMIN, INFO, PRODUCT = "Administrative", "Informational", "ProductRelated"

# jenis halaman: (kategori dataset, prior bounce, prior exit, prior page value, label tampilan)
# Page value prior = perkiraan peluang halaman itu diikuti transaksi x TRANSACTION_VALUE.
# Halaman jelajah bernilai 0 (seperti 88% sesi non-pembeli di dataset); nilainya baru naik
# kalau halaman/produk tersebut pernah mendahului transaksi pada sesi live yang direkam.
PAGE_TYPES = {
    "home":          (PRODUCT, 0.015, 0.030,   0.0, "Beranda"),
    "search":        (PRODUCT, 0.005, 0.020,   0.0, "Hasil pencarian"),
    "category":      (PRODUCT, 0.010, 0.025,   0.0, "Kategori"),
    "promo":         (PRODUCT, 0.020, 0.040,   0.0, "Promo / flash sale"),
    "shop":          (PRODUCT, 0.015, 0.035,   0.0, "Halaman toko"),
    "product":       (PRODUCT, 0.010, 0.030,   0.0, "Detail produk"),
    "cart":          (ADMIN,   0.003, 0.015, 100.0, "Keranjang"),
    "checkout":      (ADMIN,   0.001, 0.010, 200.0, "Checkout"),
    "payment":       (ADMIN,   0.001, 0.010, 225.0, "Pembayaran"),
    "purchase_done": (ADMIN,   0.000, 0.050, 250.0, "Transaksi berhasil"),
    "orders":        (ADMIN,   0.010, 0.040,   0.0, "Daftar pesanan"),
    "account":       (ADMIN,   0.010, 0.030,   0.0, "Akun / chat / notifikasi"),
    "login":         (ADMIN,   0.010, 0.030,   0.0, "Login / daftar"),
    "info":          (INFO,    0.040, 0.070,   0.0, "Bantuan / info / kebijakan"),
    "other":         (PRODUCT, 0.030, 0.050,   0.0, "Lainnya"),
}
# Produk yang diklik "Masukkan Keranjang"/"Beli Sekarang" bernilai minimal setara keranjang
ADD_TO_CART_VALUE = PAGE_TYPES["cart"][3]
# Hanya halaman "konten" ini yang PageValues-nya dipelajari dari transaksi. Halaman hub
# (beranda, pencarian, kategori, akun, ...) dibuka hampir semua orang sehingga tidak membedakan
# pembeli; kalau ikut dipelajari, satu transaksi saja membuat semua sesi tampak "bernilai".
VALUE_LEARNING_KINDS = {"product", "shop", "cart", "checkout", "payment", "purchase_done"}

SITES = {
    "shopee": "Shopee",
    "tokopedia": "Tokopedia",
    "other": "Situs lain",
}

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "June",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

NUMERIC_FEATURES = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
CATEGORICAL_FEATURES = [
    "Month", "VisitorType", "Weekend",
    "OperatingSystems", "Browser", "Region", "TrafficType",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

DONE_RE = re.compile(r"thank|terima-?kasih|success|sukses|berhasil|finish|complete|order-?placed")


# ------------------------------------------------------------------ klasifikasi URL
def detect_site(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if host == "shopee.co.id" or host.endswith(".shopee.co.id"):
        return "shopee"
    if host == "tokopedia.com" or host.endswith(".tokopedia.com"):
        return "tokopedia"
    return "other"


SHOPEE_PROMO = {"m", "mall", "flash_sale", "daily_discover", "deals", "live",
                "shopee-mall", "top_products", "find_similar_products", "official-shops"}
SHOPEE_INFO = {"docs", "legaldoc", "about", "events3", "blog", "careers", "faq"}
SHOPEE_ACCOUNT = {"chat", "notifications", "verify", "user"}
SHOPEE_RESERVED = (SHOPEE_PROMO | SHOPEE_INFO | SHOPEE_ACCOUNT |
                   {"search", "search_user", "cart", "checkout", "buyer", "payment",
                    "product", "shop", "universal-link", "seller"})


def _classify_shopee(host, segs, path):
    if host.startswith(("help.", "seller.", "careers.", "banhang.")):
        return "info"
    if not segs:
        return "home"
    first = segs[0]
    if re.search(r"-i\.\d+\.\d+$", segs[-1]) or first == "product":
        return "product"
    if re.search(r"-cat\.\d+", path):
        return "category"
    if first in ("search", "search_user"):
        return "search"
    if first == "cart":
        return "cart"
    if first in ("checkout", "payment"):
        return "purchase_done" if DONE_RE.search(path) else ("payment" if first == "payment" else "checkout")
    if first == "buyer":
        return "login"
    if first == "user":
        return "orders" if len(segs) > 1 and segs[1] == "purchase" else "account"
    if first in SHOPEE_ACCOUNT:
        return "account"
    if first in SHOPEE_PROMO:
        return "promo"
    if first in SHOPEE_INFO:
        return "info"
    if first == "shop" or (len(segs) == 1 and first not in SHOPEE_RESERVED):
        return "shop"
    return "other"


TOKO_PROMO = {"discovery", "rekomendasi", "flash-sale", "deals", "mall", "official-store",
              "b", "now", "campaign", "kejar-diskon", "top-up"}
TOKO_INFO = {"help", "bantuan", "about", "terms", "privacy", "blog", "careers", "promo",
             "kebijakan", "security", "partner", "edu", "pusat-edukasi", "syarat-ketentuan"}
TOKO_ACCOUNT = {"user", "settings", "wishlist", "inbox", "chat", "notification", "talk",
                "people", "myshop", "review", "favorite", "topads", "saldo", "membership"}
TOKO_LOGIN = {"login", "register", "reset-password", "otp", "logout"}
TOKO_ORDERS = {"order-list", "order-detail", "transaction", "purchase", "pesanan"}
TOKO_RESERVED = (TOKO_PROMO | TOKO_INFO | TOKO_ACCOUNT | TOKO_LOGIN | TOKO_ORDERS |
                 {"search", "find", "p", "cart", "checkout", "occ", "payment", "thanks"})
TOKO_SHOP_TABS = {"product", "review", "etalase", "info", "feed", "note", "campaign", "voucher"}


def _classify_tokopedia(host, segs, path):
    sub = host.split(".")[0]
    if sub in ("help", "seller", "partner", "careers", "blog", "edu"):
        return "info"
    if sub == "accounts":
        return "login"
    if sub == "pay":
        return "purchase_done" if DONE_RE.search(path) else "payment"
    if not segs:
        return "home"
    first = segs[0]
    if first in ("search", "find"):
        return "search"
    if first == "p":
        return "category"
    if first == "cart":
        return "checkout" if len(segs) > 1 and segs[1] == "shipment" else "cart"
    if first in ("checkout", "occ"):
        return "purchase_done" if DONE_RE.search(path) else "checkout"
    if first in ("payment", "thanks"):
        return "purchase_done" if (first == "thanks" or DONE_RE.search(path)) else "payment"
    if first in TOKO_ORDERS:
        return "orders"
    if first in TOKO_LOGIN:
        return "login"
    if first in TOKO_ACCOUNT:
        return "account"
    if first in TOKO_PROMO:
        return "promo"
    if first in TOKO_INFO:
        return "info"
    if len(segs) == 1:
        return "shop"
    if segs[1] in TOKO_SHOP_TABS:
        return "shop"
    return "product"   # /<toko>/<slug-produk>


def _classify_generic(segs, path):
    if not segs:
        return "home"
    rules = [
        (DONE_RE, "purchase_done"),
        (r"checkout|shipment", "checkout"),
        (r"payment|bayar", "payment"),
        (r"cart|keranjang|basket|bag", "cart"),
        (r"order|pesanan|purchase", "orders"),
        (r"login|signin|sign-in|register|signup|daftar|masuk", "login"),
        (r"account|akun|profile|setting|user|wishlist|inbox|chat|notif", "account"),
        (r"help|bantuan|faq|about|tentang|privacy|terms|kebijakan|blog|contact|kontak", "info"),
        (r"search|cari|find|\bq=", "search"),
        (r"categor|kategori|/c/|collection", "category"),
        (r"promo|sale|deal|flash|campaign|voucher", "promo"),
        (r"product|produk|item|/p/|/dp/", "product"),
    ]
    for pat, kind in rules:
        if re.search(pat, path):
            return kind
    return "other"


def classify_url(url: str) -> dict:
    """Kembalikan jenis halaman, kategori dataset (Administrative/Informational/
    ProductRelated) dan label tampilan untuk sebuah URL."""
    p = urlparse(url)
    host = (p.hostname or "").lower()
    path = (p.path or "/").lower()
    segs = [s for s in path.split("/") if s]
    site = detect_site(url)
    if site == "shopee":
        kind = _classify_shopee(host, segs, path)
    elif site == "tokopedia":
        kind = _classify_tokopedia(host, segs, path)
    else:
        kind = _classify_generic(segs, path + ("?" + p.query.lower() if p.query else ""))
    cat, _, _, _, label = PAGE_TYPES[kind]
    return {"site": site, "kind": kind, "category": cat, "label": label,
            "page_key": page_key(url, kind)}


def page_key(url: str, kind: str) -> str:
    """Identitas 'halaman' untuk statistik PageValues (seperti satu baris laporan GA).
    Produk Shopee punya 2 bentuk URL -> disatukan lewat ID item."""
    p = urlparse(url)
    host = (p.hostname or "").lower().removeprefix("www.")
    path = (p.path or "/").lower().rstrip("/") or "/"
    m = re.search(r"-i\.(\d+)\.(\d+)$", path) or re.match(r"/product/(\d+)/(\d+)", path)
    if host.endswith("shopee.co.id") and m:
        return f"shopee/item/{m.group(1)}.{m.group(2)}"
    if kind in ("search", "checkout", "payment", "purchase_done", "orders", "account", "login"):
        return f"{host}/<{kind}>"       # halaman dinamis (query/ID transaksi) -> satu halaman
    return host + path


# ------------------------------------------------------------------ fitur kontekstual
def _special_dates(year):
    """Hari belanja besar di Indonesia (setara Valentine/Mother's Day di dataset UK)."""
    days = [date(year, m, m) for m in range(1, 13)]          # 1.1 ... 12.12 (harbolnas)
    days += [date(year, 2, 14), date(year, 12, 22)]           # Valentine, Hari Ibu
    lebaran = {2025: date(2025, 3, 31), 2026: date(2026, 3, 20), 2027: date(2027, 3, 10),
               2028: date(2028, 2, 27), 2029: date(2029, 2, 14), 2030: date(2030, 2, 5)}
    if year in lebaran:
        days.append(lebaran[year])
    return days


def special_day_value(d: date) -> float:
    """Meniru definisi dataset: bernilai >0 pada 2-12 hari sebelum hari spesial,
    puncak 1.0 sekitar 6 hari sebelumnya, dibulatkan ke kelipatan 0.2."""
    best = 0.0
    for sd in _special_dates(d.year) + _special_dates(d.year + 1):
        delta = (sd - d).days
        if 1 <= delta <= 12:
            best = max(best, max(0.0, 1 - abs(delta - 6) / 6))
    return round(round(best * 5) / 5, 1)


def os_code(ua: str) -> str:
    ua = (ua or "").lower()
    if "windows" in ua:
        return "2"
    if "android" in ua:
        return "1"
    if "iphone" in ua or "ipad" in ua:
        return "3"
    if "mac os" in ua or "macintosh" in ua:
        return "4"
    if "cros" in ua or "linux" in ua:
        return "8"
    return "2"


def browser_code(ua: str) -> str:
    ua = (ua or "").lower()
    if "edg/" in ua or "edge/" in ua:
        return "5"
    if "opr/" in ua or "opera" in ua:
        return "6"
    if "samsungbrowser" in ua:
        return "8"
    if "firefox" in ua or "fxios" in ua:
        return "4"
    if "chrome" in ua or "crios" in ua:
        return "2"
    if "safari" in ua:
        return "1"
    return "2"


SEARCH_ENGINES = ("google.", "bing.", "yahoo.", "duckduckgo.", "yandex.", "ecosia.", "baidu.")
SOCIAL = ("facebook.", "instagram.", "tiktok.", "twitter.", "x.com", "t.co", "youtube.",
          "whatsapp.", "line.me", "pinterest.", "reddit.", "telegram.", "threads.")


def traffic_code(referrer: str, landing_url: str) -> str:
    """Sumber kunjungan -> kode TrafficType (asumsi, kode asli dianonimkan)."""
    q = parse_qs(urlparse(landing_url or "").query)
    medium = (q.get("utm_medium", [""])[0] or "").lower()
    if "gclid" in q or medium in ("cpc", "ppc", "paid", "ads"):
        return "13"                                     # iklan berbayar
    ref_host = (urlparse(referrer or "").hostname or "").lower()
    if not ref_host or detect_site(referrer) == detect_site(landing_url or ""):
        return "1"                                      # langsung / ketik alamat / bookmark
    if any(s in ref_host for s in SEARCH_ENGINES):
        return "2"                                      # mesin pencari
    if any(s in ref_host for s in SOCIAL):
        return "3"                                      # media sosial
    return "4"                                          # rujukan situs lain


TRAFFIC_LABEL = {"1": "Langsung", "2": "Mesin pencari", "3": "Media sosial",
                 "4": "Rujukan situs lain", "13": "Iklan berbayar"}


# ------------------------------------------------------------------ statistik halaman
class PageStats:
    """Statistik gaya Google Analytics yang dipelajari dari sesi live yang sudah
    selesai, dicampur dengan prior selama datanya masih sedikit:
    - BounceRates & ExitRates per (situs, jenis halaman)
    - PageValues per halaman (page_key) untuk jenis di VALUE_LEARNING_KINDS, seperti GA:
        (jumlah sesi berujung transaksi yang membuka halaman itu x nilai transaksi)
        / (jumlah sesi yang membuka halaman itu)"""

    KIND_FIELDS = ("entrances", "bounces", "pageviews", "exits")
    PAGE_FIELDS = ("unique_pageviews", "conversions")

    def __init__(self, path=STATS_PATH):
        self.path = path
        data = _read_json(path, {})
        self.kinds = data.get("kinds", {})
        self.pages = data.get("pages", {})

    def rates(self, site, kind, key=None):
        _, pb, pe, pv, _ = PAGE_TYPES[kind]
        k = PRIOR_WEIGHT
        s = self.kinds.get(f"{site}|{kind}", dict.fromkeys(self.KIND_FIELDS, 0))
        bounce = (s["bounces"] + k * pb) / (s["entrances"] + k)
        exit_ = (s["exits"] + k * pe) / (s["pageviews"] + k)
        if kind not in VALUE_LEARNING_KINDS:
            return bounce, exit_, pv
        p = self.pages.get(key or "", dict.fromkeys(self.PAGE_FIELDS, 0))
        value = (p["conversions"] * TRANSACTION_VALUE + k * pv) / (p["unique_pageviews"] + k)
        return bounce, exit_, value

    def update(self, site, pages, converted):
        """pages = daftar halaman (hasil session_features) sesi yang sudah selesai."""
        if not pages:
            return
        kinds = [p["kind"] for p in pages]
        for kind in kinds:
            self._bump(self.kinds, f"{site}|{kind}", "pageviews", self.KIND_FIELDS)
        self._bump(self.kinds, f"{site}|{kinds[0]}", "entrances", self.KIND_FIELDS)
        if len(kinds) == 1:
            self._bump(self.kinds, f"{site}|{kinds[0]}", "bounces", self.KIND_FIELDS)
        self._bump(self.kinds, f"{site}|{kinds[-1]}", "exits", self.KIND_FIELDS)
        for key in {p["page_key"] for p in pages if p["kind"] in VALUE_LEARNING_KINDS}:
            self._bump(self.pages, key, "unique_pageviews", self.PAGE_FIELDS)
            if converted:
                self._bump(self.pages, key, "conversions", self.PAGE_FIELDS)
        _write_json(self.path, {"kinds": self.kinds, "pages": self.pages})

    @staticmethod
    def _bump(store, key, field, fields):
        store.setdefault(key, dict.fromkeys(fields, 0))[field] += 1

    def table(self):
        """Ringkasan statistik per jenis halaman (untuk dashboard)."""
        rows = []
        for key, s in sorted(self.kinds.items()):
            site, kind = key.split("|")
            b, e, _ = self.rates(site, kind)
            rows.append({"site": site, "kind": kind, "label": PAGE_TYPES[kind][4], **s,
                         "bounce_rate": round(b, 4), "exit_rate": round(e, 4)})
        return rows

    def valued_pages(self, limit=15):
        """Halaman yang sudah 'belajar' punya nilai karena pernah mendahului transaksi."""
        rows = [{"page": key, **s, "page_value": round(
                    s["conversions"] * TRANSACTION_VALUE / (s["unique_pageviews"] + PRIOR_WEIGHT), 2)}
                for key, s in self.pages.items() if s["conversions"]]
        return sorted(rows, key=lambda r: r["page_value"], reverse=True)[:limit]


# ------------------------------------------------------------------ fitur sesi
def session_features(session: dict, stats: PageStats) -> tuple:
    """Ubah sesi (dari ekstensi atau simulasi) menjadi 17 fitur model.
    Kembalikan (features, pages, converted)."""
    pageviews = (session.get("pageviews") or [])[:MAX_PAGEVIEWS]
    counts = {ADMIN: 0, INFO: 0, PRODUCT: 0}
    durs = {ADMIN: 0.0, INFO: 0.0, PRODUCT: 0.0}
    bounces, exits, values, pages = [], [], [], []

    for pv in pageviews:
        url = str(pv.get("url", ""))
        c = classify_url(url)
        try:
            sec = float(pv.get("seconds", float(pv.get("active_ms", 0) or 0) / 1000) or 0)
        except (TypeError, ValueError):
            sec = 0.0
        sec = max(0.0, min(sec, MAX_PAGE_SECONDS))
        counts[c["category"]] += 1
        durs[c["category"]] += sec
        b, e, v = stats.rates(c["site"], c["kind"], c["page_key"])
        cart_click = bool(pv.get("cart_click"))
        if cart_click:      # klik "Masukkan Keranjang"/"Beli Sekarang" di halaman ini
            v = max(v, ADD_TO_CART_VALUE)
            c = {**c, "label": c["label"] + " + klik keranjang/beli"}
        bounces.append(b)
        exits.append(e)
        values.append(v)
        pages.append({"url": url, "title": str(pv.get("title", ""))[:150], **c,
                      "cart_click": cart_click, "seconds": round(sec, 1),
                      "bounce": round(b, 4), "exit": round(e, 4), "value": round(v, 2)})

    kinds = [p["kind"] for p in pages]
    converted = "purchase_done" in kinds

    started = session.get("started_at")
    try:
        start_dt = datetime.fromtimestamp(float(started) / 1000) if started else datetime.now()
    except (TypeError, ValueError, OSError):
        start_dt = datetime.now()
    landing = pages[0]["url"] if pages else ""
    ua = session.get("user_agent", "")

    n = len(pages)
    features = {
        "Administrative": counts[ADMIN],
        "Administrative_Duration": round(durs[ADMIN], 2),
        "Informational": counts[INFO],
        "Informational_Duration": round(durs[INFO], 2),
        "ProductRelated": counts[PRODUCT],
        "ProductRelated_Duration": round(durs[PRODUCT], 2),
        "BounceRates": round(sum(bounces) / n, 6) if n else 0.0,
        "ExitRates": round(sum(exits) / n, 6) if n else 0.0,
        "PageValues": round(sum(values) / n, 4) if n else 0.0,
        "SpecialDay": special_day_value(start_dt.date()),
        "Month": MONTHS[start_dt.month - 1],
        "VisitorType": "Returning_Visitor" if session.get("returning") else "New_Visitor",
        "Weekend": str(start_dt.weekday() >= 5),
        "OperatingSystems": os_code(ua),
        "Browser": browser_code(ua),
        "Region": str(session.get("region") or DEFAULT_REGION),
        "TrafficType": traffic_code(session.get("referrer", ""), landing),
    }
    return features, pages, converted


def insights(features: dict, pages: list, converted: bool, proba: float, threshold: float) -> list:
    """Penjelasan singkat (bahasa awam) kenapa model memberi probabilitas tersebut."""
    kinds = {p["kind"] for p in pages}
    out = []
    if converted:
        out.append("Transaksi terdeteksi: sesi sudah sampai halaman pembayaran berhasil / terima kasih.")
    elif "checkout" in kinds or "payment" in kinds:
        out.append("Pengunjung sudah masuk checkout/pembayaran, tanda niat beli yang sangat kuat.")
    elif "cart" in kinds or any(p.get("cart_click") for p in pages):
        out.append("Pengunjung membuka keranjang / klik tombol keranjang, sehingga PageValues naik "
                   "(fitur terpenting model).")
    elif features["PageValues"] > 0:
        out.append("Ada halaman yang pernah mendahului transaksi pada sesi lain, jadi PageValues > 0.")
    else:
        out.append("Belum ada keranjang/checkout dan halaman yang dibuka belum pernah mendahului "
                   "transaksi, jadi PageValues = 0. Ini fitur paling berpengaruh pada model (±60% importance).")
    zero_share = sum(p["value"] == 0 for p in pages) / len(pages)
    if features["PageValues"] > 0 and zero_share >= 0.8 and not converted:
        out.append("PageValues adalah RATA-RATA nilai semua halaman. Banyak halaman bernilai 0 "
                   "menurunkannya.")
    n_prod = features["ProductRelated"]
    if n_prod >= 20:
        out.append(f"Aktivitas produk tinggi ({n_prod} halaman), mirip sesi pembeli di dataset (median 29).")
    elif n_prod <= 3:
        out.append(f"Baru {n_prod} halaman produk dibuka. Sesi pembeli di dataset rata-rata jauh lebih panjang.")
    if features["ExitRates"] > 0.05:
        out.append("ExitRates rata-rata tinggi: halaman yang dibuka sering menjadi halaman terakhir pengunjung lain.")
    if features["SpecialDay"] > 0:
        out.append(f"Mendekati hari belanja besar (SpecialDay = {features['SpecialDay']}).")
    gap = proba - threshold
    if not converted and -0.1 < gap < 0.1:
        out.append("Probabilitas dekat threshold, jadi prediksi bisa berubah dengan satu-dua halaman berikutnya.")
    return out


def make_predictor(model):
    import pandas as pd

    def predict(features: dict) -> float:
        X = pd.DataFrame([{c: features[c] for c in FEATURES}])
        return float(model.predict_proba(X)[0, 1])
    return predict


def analyze(session: dict, predict, threshold: float, stats: PageStats) -> dict:
    """Hitung fitur + prediksi tanpa menyimpan apa pun (dipakai juga untuk simulasi)."""
    features, pages, converted = session_features(session, stats)
    proba = predict(features) if pages else 0.0
    label = int(proba >= threshold)
    return {
        "site": pages[0]["site"] if pages else session.get("site", "other"),
        "site_label": SITES.get(pages[0]["site"] if pages else "other", "Situs lain"),
        "n_pages": len(pages),
        "features": features,
        "traffic_source": TRAFFIC_LABEL.get(features["TrafficType"], "-"),
        "pages": pages,
        "current_page": pages[-1] if pages else None,
        "converted": converted,
        "probability": round(proba, 4),
        "threshold": threshold,
        "prediction": label,
        "prediction_label": "Membeli" if label else "Tidak Membeli",
        "insights": insights(features, pages, converted, proba, threshold) if pages else [],
    }


def parse_url_list(text: str) -> list:
    """Untuk simulasi: setiap baris 'URL [detik] [keranjang]' -> daftar pageview.
    Kata 'keranjang' / 'beli' / 'cart' menandai klik tombol keranjang di halaman itu."""
    pvs = []
    for line in (text or "").splitlines():
        parts = line.strip().split()
        if not parts or not parts[0].startswith("http"):
            continue
        sec = 30.0
        for tok in parts[1:]:
            try:
                sec = float(tok)
            except ValueError:
                pass
        flags = {t.lower() for t in parts[1:]}
        pvs.append({"url": parts[0], "seconds": sec,
                    "cart_click": bool(flags & {"keranjang", "beli", "cart", "+keranjang"})})
    return pvs


# ------------------------------------------------------------------ penyimpanan sesi
def _read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def load_sessions(path=SESSIONS_PATH) -> list:
    """Baca sesi tersimpan (read-only, dipakai Streamlit). Terbaru di depan."""
    data = _read_json(path, {})
    return sorted(data.values(), key=lambda s: s.get("last_seen", 0), reverse=True)


class LiveStore:
    """Menyimpan sesi live yang dikirim ekstensi, menghitung prediksi, dan
    menutup sesi yang sudah tidak aktif (lalu memperbarui statistik halaman)."""

    def __init__(self, model, threshold):
        self.predict = make_predictor(model)
        self.threshold = threshold
        self.lock = threading.Lock()
        self.stats = PageStats()
        self.sessions = _read_json(SESSIONS_PATH, {})

    def track(self, payload: dict) -> dict:
        sid = str(payload.get("session_id") or "")[:64]
        if not sid:
            raise ValueError("session_id wajib diisi")
        now = time.time()
        with self.lock:
            self._close_stale(now)
            old = self.sessions.get(sid)
            if old and old.get("closed"):
                return old
            result = analyze(payload, self.predict, self.threshold, self.stats)
            rec = {
                "session_id": sid,
                "client_id": str(payload.get("client_id", ""))[:64],
                "started_at": payload.get("started_at"),
                "first_seen": old["first_seen"] if old else now,
                "last_seen": now,
                "closed": False,
                "user_agent": str(payload.get("user_agent", ""))[:300],
                "referrer": str(payload.get("referrer", ""))[:300],
                "returning": bool(payload.get("returning")),
                **result,
            }
            self.sessions[sid] = rec
            if payload.get("ended"):
                self._close(rec)
            self._trim()
            _write_json(SESSIONS_PATH, self.sessions)
            return rec

    def end(self, sid: str) -> dict:
        with self.lock:
            rec = self.sessions.get(sid)
            if rec and not rec.get("closed"):
                self._close(rec)
                _write_json(SESSIONS_PATH, self.sessions)
            return rec

    def list(self, limit=50) -> list:
        with self.lock:
            if self._close_stale(time.time()):
                _write_json(SESSIONS_PATH, self.sessions)
            recs = sorted(self.sessions.values(), key=lambda s: s["last_seen"], reverse=True)
            return recs[:limit]

    def summary(self) -> dict:
        n_rows, n_buy = 0, 0
        if os.path.exists(EXPORT_CSV):
            with open(EXPORT_CSV, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    n_rows += 1
                    n_buy += row.get("Revenue") == "True"
        return {"labelled_sessions": n_rows, "labelled_buyers": n_buy,
                "page_stats": self.stats.table()}

    # -- internal
    def _close_stale(self, now) -> bool:
        changed = False
        for rec in self.sessions.values():
            if not rec.get("closed") and now - rec["last_seen"] > SESSION_TIMEOUT_S:
                self._close(rec)
                changed = True
        return changed

    def _close(self, rec):
        rec["closed"] = True
        if not rec.get("pages"):
            return
        self.stats.update(rec["site"], rec["pages"], rec["converted"])
        _append_export(rec)

    def _trim(self):
        if len(self.sessions) > MAX_STORED_SESSIONS:
            keep = sorted(self.sessions.values(), key=lambda s: s["last_seen"],
                          reverse=True)[:MAX_STORED_SESSIONS]
            self.sessions = {r["session_id"]: r for r in keep}


def _append_export(rec):
    """Tambahkan sesi selesai ke CSV berformat dataset (untuk melatih ulang)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    new = not os.path.exists(EXPORT_CSV)
    cols = ["session_id", "site", "started_at", "n_pages"] + FEATURES + ["Revenue", "Prediksi", "Probabilitas"]
    started = rec.get("started_at")
    try:
        started = datetime.fromtimestamp(float(started) / 1000).isoformat(timespec="seconds")
    except (TypeError, ValueError, OSError):
        started = ""
    row = {"session_id": rec["session_id"], "site": rec["site"], "started_at": started,
           "n_pages": rec["n_pages"], **rec["features"], "Revenue": str(bool(rec["converted"])),
           "Prediksi": rec["prediction"], "Probabilitas": rec["probability"]}
    with open(EXPORT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow(row)
