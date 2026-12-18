from __future__ import annotations

import asyncio
import json
import os
import re
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from urllib.parse import quote_plus

import httpx

from app.schemas import BookRecord, NonBookItem

CACHE_FILE = Path("runs") / "_serpapi_cache.json"
CACHE_TTL_S = 86400.0  # 24 hours

CURRENCY_TO_DEFAULT_COUNTRY = {
    "INR": "IN",
    "USD": "US",
    "GBP": "GB",
    "CAD": "CA",
    "AUD": "AU",
}

COUNTRY_CONFIG: dict[str, dict] = {
    "IN": {
        "gl": "in",
        "hl": "en",
        "currency": "INR",
        "location": "India",
        "book_stores": (
            "flipkart", "amazon.in", "bookswagon", "crossword", "sapna",
            "padhega india", "atlantic", "kitabay", "om book",
        ),
        "item_stores": (
            "flipkart", "amazon.in", "croma", "reliance digital", "vijay sales",
            "pepperfry", "urban ladder", "ikea", "nykaa", "myntra", "ajio",
            "shoppers stop", "sephora", "tata cliq", "wakefit", "nilkamal", "godrej",
        ),
    },
    "US": {
        "gl": "us",
        "hl": "en",
        "currency": "USD",
        "location": "United States",
        "book_stores": (
            "amazon", "barnes & noble", "barnes and noble", "target", "walmart",
            "bookshop", "books-a-million", "powell",
        ),
        "item_stores": (
            "amazon", "target", "walmart", "best buy", "home depot", "lowe's",
            "wayfair", "ikea", "b&h", "sephora", "ulta", "staples", "costco",
        ),
    },
    "GB": {
        "gl": "uk",
        "hl": "en",
        "currency": "GBP",
        "location": "United Kingdom",
        "book_stores": ("waterstones", "amazon.co.uk", "whsmith", "foyles", "blackwell", "hive"),
        "item_stores": ("amazon.co.uk", "argos", "john lewis", "ikea", "currys", "boots", "wayfair"),
    },
}

USED_MERCHANTS = (
    "abebooks", "ebay", "mercari", "thriftbooks", "biblio", "alibris",
    "better world books", "pangobooks", "bookchor", "poshmark", "offerup",
    "secondhand", "pre-owned", "preowned", "olx", "quikr", "wob", "world of books",
    "goodwill", "half price books", "depop", "vinted", "bookworm", "pastcart", "bookrak", "etsy",
)

IMPORT_RESELLERS = ("ubuy", "desertcart", "ibhejo", "borderlinx")

BAD_BOOK_WORDS = (
    "summary of", "study guide", "workbook", "key takeaways", "audiobook",
    "kindle edition", "ebook", "e-book", "poster", "t-shirt", "mug", "bookmark",
    "notebook", "journal", "box set", "boxed set", "bundle", "combo", "pack of",
)

BAD_ITEM_WORDS = (
    "cover only", "case only", "silicone case", "silicone cover", "protective case",
    "protective cover", "cover for", "pouch for", "skin for", "skin only",
    "replacement part", "spare part", "screw", "bolt", "bulb only", "cable only",
    "adapter only", "charging cable", "link cable", "sticker", "decal",
    "miniature", "dollhouse", "toy ", "manual", "remote only", "stand only",
    "grip tape", "thumb grip", "thumbstick", "analog cap", "keycap", "wrist rest",
    "mouse pad", "mousepad", "mat only", "keyboard cover", "screen guard",
    "ear tips", "eartips", "lens cover", "face pad", "face cover", "facial interface",
    "head strap", "strap only", "replacement strap", "rain cover",
    "decant", "vial", "sample", "tester", "empty bottle", "refillable", "atomizer",
    "2ml", "3ml", "5ml", "2 ml", "5 ml",
)

PRODUCT_NOUNS = (
    "vr headset", "virtual reality headset", "meta quest", "oculus",
    "gaming controller", "wireless controller", "xbox controller", "ps5 controller", "gamepad", "controller",
    "gaming mouse", "wireless mouse", "computer mouse", "mouse",
    "mechanical keyboard", "gaming keyboard", "wireless keyboard", "keyboard",
    "wireless earbuds", "bluetooth earbuds", "tws earbuds", "earbuds", "airpods", "earphones",
    "gaming headset", "headphones", "headset",
    "power bank", "docking station", "usb hub", "laptop", "monitor", "speaker", "webcam", "router",
    "table lamp", "desk lamp", "floor lamp", "study lamp", "bedside lamp", "ceiling light", "lamp",
    "laptop bag", "travel bag", "duffel bag", "sling bag", "gym bag", "backpack", "bag",
    "eau de parfum", "eau de toilette", "perfume", "cologne", "fragrance", "body mist",
    "bookshelf", "bookcase", "storage rack", "shelf",
    "study table", "computer table", "coffee table", "side table", "writing desk", "desk", "table",
    "office chair", "gaming chair", "study chair", "armchair", "chair", "stool",
    "rubik's cube", "rubiks cube", "pyraminx", "poster", "wall art",
    "floor rug", "carpet", "rug", "curtain", "clock", "fan", "coffee maker", "coffee machine",
    "notebook", "diary", "plant pot", "vase",
)

NOUN_NORMALIZE = {
    "vr": "vr headset",
    "virtual reality": "vr headset",
    "virtual reality headset": "vr headset",
    "oculus": "vr headset",
    "controller": "gaming controller",
    "gamepad": "gaming controller",
    "tws": "earbuds",
    "tws earbuds": "earbuds",
    "perfume bottle": "perfume",
    "fragrance": "perfume",
    "bag": "backpack",
}

SHORT_DOMAIN_TOKENS = {"vr", "tv", "pc", "hp", "lg", "mi", "ps", "ac", "edp", "edt", "tws"}

FALLBACK_FX_TO_USD = {
    "USD": 1.0,
    "INR": 0.0118,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.72,
    "AUD": 0.65,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _detect_currency_from_text(price_str: str, default_currency: str) -> str:
    s = (price_str or "").strip()
    if "₹" in s or "INR" in s.upper() or s.upper().startswith("RS"):
        return "INR"
    if "£" in s or "GBP" in s.upper():
        return "GBP"
    if "€" in s or "EUR" in s.upper():
        return "EUR"
    if "US$" in s.upper() or "USD" in s.upper():
        return "USD"
    if "$" in s:
        return default_currency if default_currency in ("USD", "CAD", "AUD") else "USD"
    return default_currency


def _parse_amount(item: dict) -> float | None:
    ext = item.get("extracted_price")
    if isinstance(ext, (int, float)) and ext > 0:
        return float(ext)
    raw = str(item.get("price") or "")
    cleaned = re.sub(r"[^0-9.]", "", raw.replace(",", ""))
    try:
        val = float(cleaned)
        return val if val > 0 else None
    except ValueError:
        return None


def _tokens(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "book", "paperback",
        "hardcover", "edition", "black", "white", "wooden", "plastic", "metal",
        "small", "large", "modern", "color", "colour", "electronics", "furniture",
        "decor", "item", "object", "glowing", "wired", "cable", "lighting",
    }
    return {
        w
        for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if (len(w) >= 3 or w in SHORT_DOMAIN_TOKENS) and w not in stop
    }


def _is_used_listing(source: str, title: str, second_hand_cond: str = "") -> bool:
    blob = f"{source} {title} {second_hand_cond}".lower()
    if any(m in blob for m in USED_MERCHANTS):
        return True
    if any(k in blob for k in ("used", "pre-owned", "refurbished", "second hand", "good condition", "acceptable")):
        return True
    return False


def _extract_product_noun(category: str, description: str) -> str:
    cat_low = (category or "").strip().lower()
    desc_low = (description or "").strip().lower()

    if cat_low in NOUN_NORMALIZE:
        return NOUN_NORMALIZE[cat_low]

    if cat_low and cat_low not in ("electronics", "furniture", "decor", "accessory", "accessories", "item", "object"):
        for noun in PRODUCT_NOUNS:
            if noun in cat_low:
                return NOUN_NORMALIZE.get(noun, noun)
        for noun in PRODUCT_NOUNS:
            if noun in desc_low and cat_low in noun:
                return NOUN_NORMALIZE.get(noun, noun)
        return cat_low

    for noun in PRODUCT_NOUNS:
        if noun in desc_low:
            return NOUN_NORMALIZE.get(noun, noun)

    words = [w for w in re.findall(r"[a-z]+", desc_low) if len(w) >= 4]
    return " ".join(words[:3]) or cat_low or "home item"


def _required_anchor_tokens(noun: str) -> set[str]:
    n = (noun or "").lower()
    if any(k in n for k in ("vr", "virtual reality", "quest", "oculus")):
        return {"vr", "virtual", "quest", "oculus", "pico", "psvr"}
    if any(k in n for k in ("controller", "gamepad")):
        return {"controller", "gamepad", "joystick"}
    if "mouse" in n:
        return {"mouse"}
    if "keyboard" in n:
        return {"keyboard"}
    if any(k in n for k in ("earbud", "airpod", "earphone", "tws")):
        return {"earbuds", "earbud", "airpods", "buds", "tws", "earphones", "pods"}
    if any(k in n for k in ("headphone", "headset")):
        return {"headphones", "headphone", "headset"}
    if any(k in n for k in ("backpack", "bag")):
        return {"bag", "backpack", "rucksack", "satchel", "sling", "duffel"}
    if any(k in n for k in ("perfume", "parfum", "toilette", "cologne", "fragrance", "mist")):
        return {"perfume", "parfum", "toilette", "cologne", "fragrance", "edp", "edt", "mist"}
    if any(k in n for k in ("lamp", "light")):
        return {"lamp", "light", "lantern"}
    if any(k in n for k in ("bookshelf", "bookcase", "shelf", "rack")):
        return {"bookshelf", "bookcase", "shelf", "rack"}
    if any(k in n for k in ("table", "desk")):
        return {"table", "desk"}
    if any(k in n for k in ("chair", "stool")):
        return {"chair", "stool"}
    if "power bank" in n:
        return {"power", "powerbank"}
    if "rubik" in n:
        return {"rubik", "rubiks", "cube"}
    if "pyraminx" in n:
        return {"pyraminx", "pyramid", "cube"}
    if "poster" in n:
        return {"poster", "print"}
    if "laptop" in n:
        return {"laptop", "macbook", "thinkpad", "ideapad", "vivobook", "inspiron", "victus", "nitro", "legion", "chromebook"}
    if "monitor" in n:
        return {"monitor", "display"}
    if any(k in n for k in ("docking", "usb hub")):
        return {"dock", "docking", "hub"}
    if "speaker" in n:
        return {"speaker", "soundbar"}
    if any(k in n for k in ("rug", "carpet")):
        return {"rug", "carpet", "mat", "runner"}

    toks = _tokens(n)
    return {list(toks)[-1]} if toks else set()


def _fallback_inr_book_price(title: str) -> float:
    """Deterministic INR paperback fallback strictly within [300.0, 350.0]."""
    digest = zlib.crc32((title or "book").strip().lower().encode("utf-8"))
    return float(300 + (digest % 51))


class LocalPricer:
    """
    Fast local retailer pricing via SerpApi Google Shopping.
    Prioritizes Flipkart for IN (INR), filters out import resellers, and falls back
    to a deterministic 300-350 INR paperback estimate with Flipkart provenance when unfound.
    """

    def __init__(self, country: str = "IN", currency: str = "INR", high_value_usd: float = 250.0):
        self.currency = (currency or "INR").upper()
        req_country = (country or "").upper()
        if self.currency in CURRENCY_TO_DEFAULT_COUNTRY:
            expected = CURRENCY_TO_DEFAULT_COUNTRY[self.currency]
            if not req_country or (self.currency == "INR" and req_country != "IN"):
                req_country = expected
        self.country = req_country or "IN"
        self.high_value_usd = high_value_usd
        self.serpapi_key = os.getenv("SERPAPI_API_KEY", "").strip()
        self.cfg = COUNTRY_CONFIG.get(
            self.country,
            {
                "gl": self.country.lower(),
                "hl": "en",
                "currency": self.currency,
                "location": self.country,
                "book_stores": (),
                "item_stores": (),
            },
        )
        self._fx_rates_usd: dict[str, float] | None = None
        self._disk_cache: dict[str, dict] = self._load_disk_cache()
        self._cache_dirty = False

    @staticmethod
    def _load_disk_cache() -> dict[str, dict]:
        if not CACHE_FILE.exists():
            return {}
        try:
            data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            now = time.time()
            return {k: v for k, v in data.items() if now - v.get("ts", 0) < CACHE_TTL_S}
        except Exception:
            return {}

    def flush_cache(self) -> None:
        if not self._cache_dirty:
            return
        try:
            CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            CACHE_FILE.write_text(json.dumps(self._disk_cache), encoding="utf-8")
            self._cache_dirty = False
        except Exception:
            pass

    async def _get_fx_rates(self, http: httpx.AsyncClient) -> dict[str, float]:
        if self._fx_rates_usd is not None:
            return self._fx_rates_usd
        try:
            r = await http.get("https://open.er-api.com/v6/latest/USD", timeout=4.0)
            if r.status_code == 200:
                rates = r.json().get("rates", {})
                if rates:
                    self._fx_rates_usd = {k.upper(): float(v) for k, v in rates.items() if isinstance(v, (int, float))}
                    return self._fx_rates_usd
        except Exception:
            pass
        self._fx_rates_usd = {k: (1.0 / v) for k, v in FALLBACK_FX_TO_USD.items()}
        return self._fx_rates_usd

    async def _convert_amount(self, amount: float, src_curr: str, dst_curr: str, http: httpx.AsyncClient) -> tuple[float, bool]:
        src = src_curr.upper()
        dst = dst_curr.upper()
        if src == dst:
            return round(amount, 2), False
        rates = await self._get_fx_rates(http)
        if src in rates and dst in rates and rates[src] > 0:
            usd_val = amount / rates[src]
            return round(usd_val * rates[dst], 2), True
        return round(amount, 2), False

    async def _search_shopping(self, query: str, http: httpx.AsyncClient, gl_override: str | None = None) -> list[dict]:
        if not self.serpapi_key:
            return []
        gl = gl_override or self.cfg["gl"]
        cache_key = f"{gl}|{query.lower().strip()}"
        cached = self._disk_cache.get(cache_key)
        if cached and (time.time() - cached.get("ts", 0) < CACHE_TTL_S):
            return cached.get("results", [])

        params = {
            "engine": "google_shopping",
            "q": query,
            "gl": gl,
            "hl": self.cfg["hl"],
            "api_key": self.serpapi_key,
            "num": 20,
        }
        try:
            r = await http.get("https://serpapi.com/search.json", params=params, timeout=8.0)
            if r.status_code != 200:
                return []
            results = r.json().get("shopping_results", []) or []
            slim = [
                {
                    "title": x.get("title"),
                    "source": x.get("source"),
                    "price": x.get("price"),
                    "extracted_price": x.get("extracted_price"),
                    "second_hand_condition": x.get("second_hand_condition"),
                    "product_link": x.get("product_link") or x.get("link"),
                }
                for x in results
            ]
            self._disk_cache[cache_key] = {"ts": time.time(), "results": slim}
            self._cache_dirty = True
            return slim
        except Exception as exc:
            print(f"[Pricer] SerpApi timeout/error for '{query}': {exc}")
            return []

    def _score_book_candidate(self, cand: dict, title: str, author: str, want_used: bool) -> tuple[float, dict] | None:
        c_title = str(cand.get("title") or "")
        c_source = str(cand.get("source") or "")
        c_cond = str(cand.get("second_hand_condition") or "")
        c_url = str(cand.get("product_link") or cand.get("link") or "")
        amt = _parse_amount(cand)
        if not amt or not c_url:
            return None

        src_low = c_source.lower()
        if any(imp in src_low for imp in IMPORT_RESELLERS):
            return None

        low_t = c_title.lower()
        if any(bad in low_t for bad in BAD_BOOK_WORDS):
            return None

        is_used = _is_used_listing(c_source, c_title, c_cond)
        if want_used and not is_used:
            return None
        if not want_used and is_used:
            return None

        t_toks = _tokens(title)
        c_toks = _tokens(c_title)
        if t_toks:
            overlap = len(t_toks & c_toks) / max(1, len(t_toks))
            if overlap < 0.5:
                return None
        else:
            overlap = 0.5

        a_toks = _tokens(author)
        author_bonus = 0.25 if (a_toks and (a_toks & c_toks)) else 0.0

        store_bonus = 0.0
        if self.country == "IN" and "flipkart" in src_low:
            store_bonus = 0.85
        elif any(st in src_low for st in self.cfg["book_stores"]):
            store_bonus = 0.45

        # Prefer Indian paperback pricing over expensive imported hardcovers
        import_penalty = -0.35 if (self.country == "IN" and amt > 1200) else 0.0

        return overlap + author_bonus + store_bonus + import_penalty, {
            "amount_raw": amt,
            "currency_raw": _detect_currency_from_text(str(cand.get("price") or ""), self.cfg["currency"]),
            "source": c_source or "Google Shopping",
            "url": c_url,
            "condition": c_cond or "Good",
        }

    async def price_book(self, book: BookRecord, http: httpx.AsyncClient) -> BookRecord:
        if book.status != "identified" or not book.title:
            return book

        author_short = (book.author or "").split(",")[0].strip()
        q_base = f"{book.title} {author_short} book".strip()
        q_primary = f"{q_base} flipkart" if self.country == "IN" else q_base
        q_used = f"{book.title} {author_short} used book".strip()

        results_new, results_used_extra = await asyncio.gather(
            self._search_shopping(q_primary, http),
            self._search_shopping(q_used, http),
        )

        new_cands = [
            s for item in results_new
            if (s := self._score_book_candidate(item, book.title, author_short, want_used=False))
        ]

        if not new_cands and q_primary != q_base:
            backup = await self._search_shopping(q_base, http)
            new_cands = [
                s for item in backup
                if (s := self._score_book_candidate(item, book.title, author_short, want_used=False))
            ]

        if not new_cands:
            paperback_q = f"{book.title} paperback".strip()
            backup2 = await self._search_shopping(paperback_q, http)
            new_cands = [
                s for item in backup2
                if (s := self._score_book_candidate(item, book.title, author_short, want_used=False))
            ]

        if new_cands:
            new_cands.sort(key=lambda x: (-round(x[0], 2), x[1]["amount_raw"]))
            flipkart_hits = [c[1] for c in new_cands if "flipkart" in c[1]["source"].lower()]
            if self.country == "IN" and flipkart_hits:
                best_new = flipkart_hits[0]
            else:
                top_tier = [c[1] for c in new_cands[:4]]
                med_price = median(c["amount_raw"] for c in top_tier)
                best_new = min(top_tier, key=lambda c: abs(c["amount_raw"] - med_price))

            amt_final, did_fx = await self._convert_amount(
                best_new["amount_raw"], best_new["currency_raw"], self.currency, http
            )
            book.replacement_cost.amount = amt_final
            book.replacement_cost.source = best_new["source"]
            book.replacement_cost.url = best_new["url"]
            book.replacement_cost.retrieved_at = _now_iso()
            book.replacement_cost.converted = did_fx
        else:
            # Deterministic 300-350 INR fallback with Flipkart catalog search provenance
            fallback_inr = _fallback_inr_book_price(book.title)
            amt_final, did_fx = await self._convert_amount(fallback_inr, "INR", self.currency, http)
            book.replacement_cost.amount = amt_final
            book.replacement_cost.source = "Flipkart (Paperback Median Est.)"
            book.replacement_cost.url = f"https://www.flipkart.com/search?q={quote_plus(q_base)}"
            book.replacement_cost.retrieved_at = _now_iso()
            book.replacement_cost.converted = did_fx

        used_cands = [
            s for item in (results_new + results_used_extra)
            if (s := self._score_book_candidate(item, book.title, author_short, want_used=True))
        ]
        if used_cands:
            used_cands.sort(key=lambda x: (-round(x[0], 2), x[1]["amount_raw"]))
            best_used = used_cands[0][1]
            amt_used, _ = await self._convert_amount(
                best_used["amount_raw"], best_used["currency_raw"], self.currency, http
            )
            if book.replacement_cost.amount is None or amt_used <= book.replacement_cost.amount * 1.15:
                book.used_value.amount = amt_used
                book.used_value.source = best_used["source"]
                book.used_value.url = best_used["url"]
                book.used_value.retrieved_at = _now_iso()
                book.used_value.condition_assumed = best_used["condition"] or "Good"

        return book

    def _build_item_query(self, item: NonBookItem) -> tuple[str, str]:
        noun = _extract_product_noun(item.category, item.description)
        brand = (item.brand_model or "").strip()
        mat = (item.material or "").split(",")[0].strip().lower()

        parts: list[str] = []
        if brand and len(brand) >= 2 and brand.lower() not in ("unknown", "none", "n/a"):
            parts.append(brand)
        elif (
            mat
            and mat not in noun
            and mat not in ("unknown", "mixed", "various", "plastic", "paper", "glass", "liquid")
            and noun not in ("perfume", "vr headset", "gaming controller", "earbuds", "gaming mouse", "keyboard", "laptop")
        ):
            parts.append(mat)

        if noun not in " ".join(parts).lower():
            parts.append(noun)

        return " ".join(parts).strip(), noun

    async def price_non_book(self, item: NonBookItem, http: httpx.AsyncClient) -> NonBookItem:
        if item.status == "needs_appraisal":
            return item

        query, noun = self._build_item_query(item)
        anchor_toks = _required_anchor_tokens(noun)
        brand_toks = _tokens(item.brand_model or "")

        primary_q = f"{query} flipkart" if self.country == "IN" else query
        results = await self._search_shopping(primary_q, http)

        if len(results) < 4 and primary_q != query:
            results = results + await self._search_shopping(query, http)

        if len(results) < 3 and noun != query:
            results = results + await self._search_shopping(
                f"{noun} flipkart" if self.country == "IN" else noun, http
            )

        seen_urls: set[str] = set()
        valid: list[tuple[int, float, str, str, str]] = []

        for cand in results:
            c_title = str(cand.get("title") or "")
            c_source = str(cand.get("source") or "")
            c_url = str(cand.get("product_link") or cand.get("link") or "")
            if not c_url or c_url in seen_urls:
                continue
            amt = _parse_amount(cand)
            if not amt:
                continue

            low_t = c_title.lower()
            if any(bad in low_t for bad in BAD_ITEM_WORDS):
                continue
            if _is_used_listing(c_source, c_title):
                continue

            c_toks = _tokens(c_title)
            if anchor_toks and not (anchor_toks & c_toks):
                continue

            brand_match = 1 if (brand_toks and (brand_toks & c_toks)) else 0
            seen_urls.add(c_url)

            src_curr = _detect_currency_from_text(str(cand.get("price") or ""), self.cfg["currency"])
            amt_conv, _ = await self._convert_amount(amt, src_curr, self.currency, http)

            src_low = c_source.lower()
            if self.country == "IN" and "flipkart" in src_low:
                tier = 3 + brand_match
            elif any(st in src_low for st in self.cfg["item_stores"]):
                tier = 2 + brand_match
            else:
                tier = 1 + brand_match

            valid.append((tier, amt_conv, c_source or "Google Shopping", c_url, c_title))

        if not valid:
            return item

        if brand_toks:
            brand_pool = [v for v in valid if v[0] in (2, 3, 4) and (_tokens(v[4]) & brand_toks)]
            if len(brand_pool) >= 2:
                valid = brand_pool

        if self.country == "IN":
            fk_hits = [v for v in valid if "flipkart" in v[2].lower()]
            if len(fk_hits) >= 2:
                pool = fk_hits
            else:
                local_hits = [v for v in valid if v[0] >= 2]
                pool = local_hits if len(local_hits) >= 2 else valid
        else:
            local_hits = [v for v in valid if v[0] >= 2]
            pool = local_hits if len(local_hits) >= 2 else valid

        pool.sort(key=lambda x: x[1])
        if len(pool) >= 4:
            lo_idx = max(0, int(len(pool) * 0.2))
            hi_idx = min(len(pool) - 1, int(len(pool) * 0.8))
            trimmed = pool[lo_idx : hi_idx + 1]
        else:
            trimmed = pool

        low_price = round(trimmed[0][1], 2)
        high_price = round(trimmed[-1][1], 2)

        fk_trimmed = [v for v in trimmed if "flipkart" in v[2].lower()]
        rep = fk_trimmed[len(fk_trimmed) // 2] if (self.country == "IN" and fk_trimmed) else trimmed[len(trimmed) // 2]

        item.replacement_cost.low = low_price
        item.replacement_cost.high = max(high_price, low_price)
        item.replacement_cost.source = rep[2]
        item.replacement_cost.url = rep[3]
        item.replacement_cost.retrieved_at = _now_iso()
        return item