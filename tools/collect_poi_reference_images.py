# ==============================================================================
# TOOL: Lam Dong V5 POI Reference Gallery Collector (Stage V5-1)
# RESPONSIBILITY:
#   Build the per-POI reference photo gallery for the V5 retrieval engine from
#   licensed / web sources, fully resumable and quota-safe:
#     search   : query every POI of data/lamdong_v1/lamdong_poi_master.csv on
#                (A) Openverse (Flickr CC + Wikimedia, OAuth client credentials)
#                (A) Wikimedia Commons (geosearch around the POI + file search)
#                (B) SerpApi Google Images — only POIs still short of photos,
#                    1 query / POI, hard budget, --dry-run lists queries first
#                Every API answer is cached on disk (never paid twice).
#     download : fetch each candidate, resize (max side 640 px, JPEG), SHA-256 + dHash
#     clean    : exact / near duplicate removal, CLIP ViT-L/14 image-text gate,
#                per-POI outlier removal; caches CLIP embeddings for GĐ 2
#     split    : gallery / VAL (by creator) / T1 candidates (web photos held out,
#                copied to ..\eval_images\lamdong_v5_test_inbox for team review)
#     report   : per-POI coverage + checklist of POIs short of photos
#   Raw images live OUTSIDE the repo (..\poi_gallery_cache); the repo keeps only
#   data/lamdong_v1/poi_gallery_manifest.jsonl (URL, source, license, creator,
#   hashes, status) and the reports in docs/places365/.
#
# Usage:
#   python tools/collect_poi_reference_images.py search --sources openverse,wikimedia
#   python tools/collect_poi_reference_images.py download
#   python tools/collect_poi_reference_images.py clean
#   python tools/collect_poi_reference_images.py search --sources serpapi --dry-run
#   python tools/collect_poi_reference_images.py search --sources serpapi --max-serpapi 200
#   python tools/collect_poi_reference_images.py split
#   python tools/collect_poi_reference_images.py report
#   Add ONE new POI without touching the others (no re-split, T1 kept as is):
#   python tools/collect_poi_reference_images.py search --poi-ids <poi_id>
#   python tools/collect_poi_reference_images.py download --poi-ids <poi_id>
#   python tools/collect_poi_reference_images.py clean --poi-ids <poi_id>
#   python tools/collect_poi_reference_images.py assign-gallery --poi-ids <poi_id>
#   Team photos saved by hand in ..\eval_images\lamdong_reference_inbox\<venue_slug>\ :
#   python tools/collect_poi_reference_images.py ingest-inbox --poi-ids <poi_id>   (then clean / assign-gallery)
# ==============================================================================

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from tools.build_hcmc_osm_pois import normalize_vn_text  # noqa: E402
from tools.build_lamdong_poi_master import _TYPE_WORDS, _WEAK_TOKENS, core_name, primary_type  # noqa: E402

PARENT_DIR = os.path.dirname(ROOT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data", "lamdong_v1")
DOCS_DIR = os.path.join(ROOT_DIR, "docs", "places365")
MASTER_CSV = os.path.join(DATA_DIR, "lamdong_poi_master.csv")
MANIFEST_JSONL = os.path.join(DATA_DIR, "poi_gallery_manifest.jsonl")
CACHE_DIR = os.path.join(PARENT_DIR, "poi_gallery_cache")
T1_INBOX = os.path.join(PARENT_DIR, "eval_images", "lamdong_v5_test_inbox")
REFERENCE_INBOX = os.path.join(PARENT_DIR, "eval_images", "lamdong_reference_inbox")
_INBOX_EXT = (".jpg", ".jpeg", ".png", ".webp")
T1_MANIFEST = os.path.join(DOCS_DIR, "eval_manifest_lamdong_v5_t1.csv")
COVERAGE_JSON = os.path.join(DOCS_DIR, "lamdong_v5_coverage_report.json")
CHECKLIST_CSV = os.path.join(DOCS_DIR, "lamdong_v5_short_poi_checklist.csv")
SUPPORTED_CSV = os.path.join(DATA_DIR, "lamdong_v5_supported_pois.csv")
# Team decision 24/12/2026: long-tail POIs with < 10 clean photos are "not supported yet"
MIN_KEPT_LONG_TAIL = 10
ENV_PATH = os.path.join(ROOT_DIR, ".env")

MAX_SIDE = 640
MIN_SHORT_SIDE = 200
TARGET_PER_POI = 15
MAX_CANDIDATES_PER_POI = 80

# Wikimedia geosearch radius by category (m)
GEO_RADIUS_M = {
    "viewpoint": 600, "park": 500, "landmark": 400, "religious": 250, "museum": 250,
    "market": 250, "public_space": 300, "cafe": 120, "hotel_or_resort": 150, "homestay": 120,
}
SOURCE_PRIORITY = {"wikimedia": 0, "openverse": 1, "serpapi": 2, "inbox": 3}
LOCATION_TOKENS = ("da lat", "dalat", "lam dong", "vietnam", "viet nam", "bao loc", "lac duong",
                   "duc trong", "di linh", "langbiang", "lam ha", "don duong")
_STREET_DASHCAM_DOMAINS = ("mapillary.com", "kartaview.org", "openstreetcam.org")

MANIFEST_FIELDS_ORDER = (
    "cand_id", "poi_id", "venue_slug", "source", "query", "url", "landing_url", "title", "creator",
    "license", "width", "height", "match", "status", "reject_reason", "file", "sha256", "dhash",
    "clip_own", "clip_neg", "clip_poi_sim", "split",
)


# ------------------------------------------------------------------------------
# Small utilities
# ------------------------------------------------------------------------------
def load_env(path: str = ENV_PATH) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if not os.path.exists(path):
        return env
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def cand_id_for(poi_id: str, url: str) -> str:
    return hashlib.sha1(f"{poi_id}|{url}".encode("utf-8")).hexdigest()[:16]


def load_master(path: str = MASTER_CSV) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r.get("lat") and r.get("lon") and r.get("review_status") != "rejected"]


# English words too generic to identify a place on their own ("Dalat View Hotel",
# "The Mountain View Cafe", "Dalat Palace" would all match any "view/palace ... dalat")
_GENERIC_EN = {"view", "views", "palace", "house", "home", "city", "center", "centre", "inn", "villa",
               "villas", "boutique", "heritage", "lodge", "hostel", "land", "farm", "valley", "star",
               "lounge", "bar", "restaurant", "station", "railway", "market", "square", "flower", "flowers",
               "zen", "lake", "old", "new", "green", "blue", "golden", "gold", "sunny", "cloud", "forest"}


def distinctive_tokens(name: str) -> List[str]:
    return [t for t in core_name(name).split()
            if not t.isdigit() and t not in _WEAK_TOKENS and t not in _GENERIC_EN and len(t) >= 2]


_EXTRA_TYPE_WORDS = (("palace", "palace_or_shrine"), ("dinh", "palace_or_shrine"), ("monastery", "monastery"),
                     ("cathedral", "church"), ("falls", "waterfall"), ("museum", "museum"), ("bao tang", "museum"))


def types_in_text(text: str) -> set:
    toks = normalize_vn_text(text).split()
    found = set()
    for word, typ in tuple(_TYPE_WORDS) + _EXTRA_TYPE_WORDS:
        w = word.split()
        if any(toks[i:i + len(w)] == w for i in range(len(toks))):
            found.add(typ)
    return found


def ownership_score(text: str, poi: Dict[str, Any]) -> float:
    """How specifically `text` names this POI: matched distinctive tokens (best of name and
    aliases) + 2 when the POI's place type (waterfall, palace, pass...) is written in the text."""
    t = " " + normalize_vn_text(text) + " "
    best = 0.0
    for n in [poi["name"]] + [a for a in str(poi.get("aliases") or "").split("|") if a.strip()]:
        toks = distinctive_tokens(n)
        if toks and all(f" {tok} " in t for tok in toks):
            best = max(best, float(len(toks)))
        full = normalize_vn_text(n)
        if full and f" {full} " in t:
            best = max(best, float(len(full.split())) + 0.5)
    typ = primary_type(poi["name"])
    if best > 0 and typ and typ in types_in_text(text):
        best += 2.0
    return best


def build_queries(poi: Dict[str, Any], max_queries: int = 4) -> List[str]:
    """ASCII name, ASCII aliases, and '<core> dalat' — deduplicated, in that order."""
    names = [poi["name"]] + [a for a in str(poi.get("aliases") or "").split("|") if a.strip()]
    out: List[str] = []
    for n in names:
        q = normalize_vn_text(n)
        if q and q not in out:
            out.append(q)
    core = " ".join(distinctive_tokens(poi["name"]))
    if core and len(core.split()) <= 2:
        q = f"{core} dalat" if poi.get("zone") != "baoloc_core" else f"{core} bao loc"
        if q not in out:
            out.append(q)
    return out[:max_queries]


OTHER_PLACE_TOKENS = ("vung tau", "tphcm", "tp hcm", "ho chi minh", "sai gon", "saigon", "ha noi", "hanoi",
                      "nha trang", "da nang", "hue", "can tho", "hai phong", "quan 10", "quan 1 ", "phu quoc",
                      "ha long", "sapa", "sa pa", "binh duong", "dong nai", "khanh hoa", "ninh thuan", "phan thiet",
                      "mui ne", "buon ma thuot", "dak lak", "dak nong", "gia lai", "dinh quan", "thailand", "cambodia", "laos", "china",
                      "japan", "korea", "france", "paris", "italy", "usa", "california", "canada", "montreal")


OTHER_PLACE_TOKENS = OTHER_PLACE_TOKENS + ("go cong", "tien giang", "ben tre", "long an", "vinh long", "an giang",
                                           "kien giang", "nghe an", "thanh hoa", "nam dinh", "bac ninh", "quang ninh",
                                           "quang nam", "quang ngai", "binh dinh", "phu yen", "kon tum", "tay ninh",
                                           "vung tau", "ba ria", "bien hoa", "thu duc", "cu chi", "philippines", "taiwan")

# A different kind of place written in the title ("Liên Khương Airport" for Thác Liên
# Khương, "Linh Son Road" for Chùa Linh Sơn) -> not a photo of this POI. Skipped when the
# word is part of the POI's own name ("Đường hầm Đất sét", "Trường Cao đẳng Sư phạm").
CONFLICT_WORDS = ("san bay", "airport", "road", "street", "duong", "highway", "quoc lo", "school", "truong",
                  "university", "benh vien", "hospital", "nghia trang", "cemetery", "ben xe", "bus station")


def _phrase_in(phrase: str, padded_text: str) -> bool:
    return bool(phrase) and f" {phrase} " in padded_text


def text_matches_poi(text: str, poi: Dict[str, Any], min_ratio: float = 1.0) -> bool:
    """True when the (title + tags + description) text names this POI.
    - a 2+ token name must appear as a contiguous phrase (core words, or the full name);
      with min_ratio < 1 (SerpApi titles) enough core words may appear anywhere
    - a single distinctive token needs a Lam Dong / Vietnam location word, and a short
      one (<= 4 letters, e.g. 'lang' of 'Hồ Lắng') needs the full name phrase
    - text that names another province / country but no Lam Dong place is rejected"""
    t = " " + normalize_vn_text(text) + " "
    has_local = any(f" {loc} " in t for loc in LOCATION_TOKENS)
    # another province / country named in the text: reject even when "Đà Lạt" also appears
    # ("Lưng Chừng Mây - Định Quán - Đồng Nai: một Đà Lạt thu nhỏ", "Tour Sài Gòn - Đà Lạt")
    if any(f" {o.strip()} " in t for o in OTHER_PLACE_TOKENS):
        return False
    names = [poi["name"]] + [a for a in str(poi.get("aliases") or "").split("|") if a.strip()]
    own = " " + " ".join(normalize_vn_text(n) for n in names) + " "
    if any(f" {w} " in t and f" {w} " not in own for w in CONFLICT_WORDS):
        return False
    # pagoda / church names repeat all over Vietnam: demand a Lam Dong place word
    if str(poi.get("category") or "") == "religious" and not has_local:
        return False
    for n in names:
        full = normalize_vn_text(n)
        toks = distinctive_tokens(n)
        if len(full.split()) >= 2 and _phrase_in(full, t) and (toks or has_local):
            return True
        if not toks:
            continue  # only generic words left ("Dalat View Hotel"): handled by the full phrase above
        if len(toks) >= 2:
            if _phrase_in(" ".join(toks), t):
                return True
            if min_ratio < 1.0 and sum(1 for tok in toks if f" {tok} " in t) / len(toks) >= min_ratio - 1e-9:
                return True
            continue
        tok = toks[0]
        if len(tok) <= 4:
            continue  # too ambiguous alone: only the full-phrase check above can match
        if f" {tok} " in t and has_local:
            return True
    return False


class JsonCache:
    """Append-only JSONL cache per source: query key -> raw API result (never re-queried).
    A legacy whole-file JSON cache at the same path stem is imported once."""

    def __init__(self, path: str):
        self.path = path[:-5] + ".jsonl" if path.endswith(".json") else path
        self.lock = threading.Lock()
        self.data: Dict[str, Any] = {}
        legacy = path if path.endswith(".json") else None
        if legacy and os.path.exists(legacy) and not os.path.exists(self.path):
            with open(legacy, "r", encoding="utf-8") as f:
                old = json.load(f)
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8", newline="\n") as f:
                for k, v in old.items():
                    f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")
            os.replace(legacy, legacy + ".imported")
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:  # torn last line after a kill
                        continue
                    self.data[rec["k"]] = rec["v"]

    def get(self, key: str) -> Any:
        return self.data.get(key)

    def put(self, key: str, value: Any) -> None:
        with self.lock:
            self.data[key] = value
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")


def http_json(url: str, headers: Optional[Dict[str, str]] = None, data: Optional[bytes] = None,
              timeout: int = 30, retries: int = 4) -> Any:
    """GET/POST JSON with backoff that honours Retry-After on 429/5xx."""
    last: Optional[Exception] = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 500, 502, 503, 504):
                ra = e.headers.get("Retry-After")
                wait = float(ra) if ra and ra.isdigit() and float(ra) < 120 else 2.0 * (attempt + 1) ** 2
                if e.code == 429 and ra and ra.isdigit() and float(ra) >= 120:
                    raise
                time.sleep(wait)
                continue
            raise
        except Exception as e:  # network hiccup
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise last if last else RuntimeError("http_json failed")


# ------------------------------------------------------------------------------
# Source adapters. Each returns candidate dicts:
#   {source, query, url, landing_url, title, creator, license, width, height, match}
# `match` = "text" (title/tags name the POI) or "geo" (taken near the coordinates).
# ------------------------------------------------------------------------------
class OpenverseClient:
    API = "https://api.openverse.org/v1"

    def __init__(self, client_id: str, client_secret: str, user_agent: str,
                 http: Callable[..., Any] = http_json, min_interval_s: float = 0.7):
        self.client_id, self.client_secret, self.ua = client_id, client_secret, user_agent
        self.http = http
        self.min_interval_s = min_interval_s
        self._token: Optional[str] = None
        self._token_exp = 0.0
        self._last = 0.0

    def _auth(self) -> str:
        if self._token and time.time() < self._token_exp - 60:
            return self._token
        data = urllib.parse.urlencode({"client_id": self.client_id, "client_secret": self.client_secret,
                                       "grant_type": "client_credentials"}).encode()
        tok = self.http(f"{self.API}/auth_tokens/token/", {"User-Agent": self.ua}, data)
        self._token = tok["access_token"]
        self._token_exp = time.time() + float(tok.get("expires_in") or 3600)
        return self._token

    def search(self, query: str, page_size: int = 50, page: int = 1) -> Dict[str, Any]:
        wait = self.min_interval_s - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        qs = urllib.parse.urlencode({"q": query, "page_size": page_size, "page": page, "mature": "false"})
        return self.http(f"{self.API}/images/?{qs}", {"Authorization": f"Bearer {self._auth()}", "User-Agent": self.ua})

    @staticmethod
    def to_candidates(raw: Dict[str, Any], query: str, poi: Dict[str, Any]) -> List[Dict[str, Any]]:
        out = []
        for x in raw.get("results") or []:
            tags = " ".join(t.get("name", "") for t in (x.get("tags") or []) if isinstance(t, dict))
            text = " ".join(str(x.get(k) or "") for k in ("title", "description")) + " " + tags
            if not text_matches_poi(text, poi):
                continue
            url = x.get("url") or ""
            if not url or any(d in url for d in _STREET_DASHCAM_DOMAINS):
                continue
            out.append({
                "source": "openverse", "query": query, "url": url,
                "landing_url": x.get("foreign_landing_url") or "", "title": str(x.get("title") or "")[:200],
                "creator": str(x.get("creator") or ""), "license": f"cc-{x.get('license')}" if x.get("license") else "",
                "width": x.get("width"), "height": x.get("height"), "match": "text",
                "provider": x.get("source") or "",
            })
        return out


class WikimediaClient:
    API = "https://commons.wikimedia.org/w/api.php"

    def __init__(self, user_agent: str, http: Callable[..., Any] = http_json, min_interval_s: float = 1.0):
        self.ua, self.http, self.min_interval_s = user_agent, http, min_interval_s
        self._last = 0.0

    def _call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        wait = self.min_interval_s - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        params = dict(params, format="json", maxlag="5")
        return self.http(f"{self.API}?{urllib.parse.urlencode(params)}", {"User-Agent": self.ua})

    _II = {"prop": "imageinfo", "iiprop": "url|mime|size|extmetadata", "iiurlwidth": str(MAX_SIDE),
           "iiextmetadatafilter": "LicenseShortName|Artist|ObjectName|ImageDescription"}

    def geosearch(self, lat: float, lon: float, radius_m: int, limit: int = 50) -> Dict[str, Any]:
        return self._call(dict(self._II, action="query", generator="geosearch", ggsnamespace="6",
                               ggscoord=f"{lat:.6f}|{lon:.6f}", ggsradius=str(int(radius_m)), ggslimit=str(limit)))

    def text_search(self, query: str, limit: int = 40) -> Dict[str, Any]:
        return self._call(dict(self._II, action="query", generator="search", gsrnamespace="6",
                               gsrsearch=query, gsrlimit=str(limit)))

    @staticmethod
    def to_candidates(raw: Dict[str, Any], query: str, poi: Dict[str, Any], match: str,
                      other_pois: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
        """match='geo': photos taken near the POI. A geo photo whose title names a
        DIFFERENT master-list POI (and not this one) is skipped, e.g. a 'Domaine de
        Marie' photo found within 600 m of Hồ Xuân Hương."""
        import re as _re
        out = []
        pages = (raw.get("query") or {}).get("pages") or {}
        for p in pages.values():
            ii = (p.get("imageinfo") or [{}])[0]
            if str(ii.get("mime") or "").lower() not in ("image/jpeg", "image/png", "image/webp"):
                continue
            meta = ii.get("extmetadata") or {}

            def _m(k: str) -> str:
                return _re.sub(r"<[^>]+>", " ", str((meta.get(k) or {}).get("value") or "")).strip()

            title = str(p.get("title") or "").replace("File:", "")
            text = f"{title} {_m('ObjectName')} {_m('ImageDescription')}"
            this_match = match
            if text_matches_poi(text, poi):
                this_match = "text"
            elif match == "text":
                continue
            elif any(o["poi_id"] != poi["poi_id"] and text_matches_poi(text, o) for o in other_pois):
                continue
            url = ii.get("thumburl") or ii.get("url") or ""
            if not url:
                continue
            out.append({
                "source": "wikimedia", "query": query, "url": url, "landing_url": ii.get("descriptionurl") or "",
                "title": title[:200], "creator": _m("Artist")[:120], "license": _m("LicenseShortName"),
                "width": ii.get("width"), "height": ii.get("height"), "match": this_match, "provider": "wikimedia",
            })
        return out


class SerpApiClient:
    API = "https://serpapi.com/search.json"

    def __init__(self, api_key: str, http: Callable[..., Any] = http_json):
        self.api_key, self.http = api_key, http
        self.calls = 0

    def account(self) -> Dict[str, Any]:
        return self.http("https://serpapi.com/account.json?" + urllib.parse.urlencode({"api_key": self.api_key}))

    def google_images(self, query: str) -> Dict[str, Any]:
        self.calls += 1
        qs = urllib.parse.urlencode({"engine": "google_images", "q": query, "gl": "vn", "hl": "vi",
                                     "api_key": self.api_key})
        return self.http(f"{self.API}?{qs}", timeout=60)

    @staticmethod
    def to_candidates(raw: Dict[str, Any], query: str, poi: Dict[str, Any], limit: int = 40) -> List[Dict[str, Any]]:
        out = []
        for x in (raw.get("images_results") or [])[: limit * 2]:
            text = f"{x.get('title') or ''} {x.get('source') or ''}"
            if not text_matches_poi(text, poi, min_ratio=0.67):
                continue
            url = x.get("original") or ""
            if not url.startswith("http"):
                continue
            out.append({
                "source": "serpapi", "query": query, "url": url, "landing_url": x.get("link") or "",
                "title": str(x.get("title") or "")[:200], "creator": str(x.get("source") or ""),
                "license": "unknown_copyright_research_only", "width": x.get("original_width"),
                "height": x.get("original_height"), "match": "text", "provider": str(x.get("source") or ""),
            })
            if len(out) >= limit:
                break
        return out


def serpapi_query_for(poi: Dict[str, Any]) -> str:
    place = "Bảo Lộc" if poi.get("zone") == "baoloc_core" else ("Lâm Đồng" if poi.get("zone") == "ql20_corridor_landmarks" else "Đà Lạt")
    name = poi["name"]
    if normalize_vn_text(place) in normalize_vn_text(name) or "dalat" in normalize_vn_text(name):
        return name
    return f"{name} {place}"


# ------------------------------------------------------------------------------
# Manifest I/O
# ------------------------------------------------------------------------------
def load_manifest(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    path = path or MANIFEST_JSONL  # module global read at call time (tests redirect it)
    out: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[r["cand_id"]] = r
    return out


def save_manifest(rows: Dict[str, Dict[str, Any]], path: Optional[str] = None) -> None:
    path = path or MANIFEST_JSONL  # module global read at call time (tests redirect it)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in sorted(rows.values(), key=lambda x: (x["venue_slug"], SOURCE_PRIORITY.get(x["source"], 9), x["cand_id"])):
            ordered = {k: r.get(k) for k in MANIFEST_FIELDS_ORDER if k in r}
            ordered.update({k: v for k, v in r.items() if k not in ordered})
            f.write(json.dumps(ordered, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def add_candidates(manifest: Dict[str, Dict[str, Any]], poi: Dict[str, Any], cands: Iterable[Dict[str, Any]]) -> int:
    seen_urls = {r["url"] for r in manifest.values() if r["poi_id"] == poi["poi_id"]}
    n_poi = sum(1 for r in manifest.values() if r["poi_id"] == poi["poi_id"])
    added = 0
    for c in cands:
        if c["url"] in seen_urls or n_poi >= MAX_CANDIDATES_PER_POI:
            continue
        cid = cand_id_for(poi["poi_id"], c["url"])
        manifest[cid] = dict(c, cand_id=cid, poi_id=poi["poi_id"], venue_slug=poi["venue_slug"],
                             status="candidate", reject_reason="", split="")
        seen_urls.add(c["url"])
        n_poi += 1
        added += 1
    return added


def kept_count_by_poi(manifest: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in manifest.values():
        if r.get("status") == "kept":
            out[r["poi_id"]] = out.get(r["poi_id"], 0) + 1
    return out


# ------------------------------------------------------------------------------
# search
# ------------------------------------------------------------------------------
def search_free_sources(pois: Sequence[Dict[str, Any]], manifest: Dict[str, Dict[str, Any]],
                        sources: Sequence[str], env: Dict[str, str], cache_dir: str = CACHE_DIR,
                        all_pois: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    all_pois = list(all_pois if all_pois is not None else pois)
    ua = env.get("WIKIMEDIA_USER_AGENT") or env.get("WIKIMEDIA_UA") or ""
    if not ua:
        raise SystemExit("WIKIMEDIA_USER_AGENT missing in .env")
    ov = OpenverseClient(env.get("OPENVERSE_CLIENT_ID", ""), env.get("OPENVERSE_CLIENT_SECRET", ""), ua) if "openverse" in sources else None
    wm = WikimediaClient(ua) if "wikimedia" in sources else None
    ov_cache = JsonCache(os.path.join(cache_dir, "queries", "openverse.json"))
    wm_cache = JsonCache(os.path.join(cache_dir, "queries", "wikimedia.json"))
    stats = {"pois": 0, "added": 0, "api_calls": 0, "errors": 0}

    for i, poi in enumerate(pois, 1):
        added = 0
        lat, lon = float(poi["lat"]), float(poi["lon"])
        try:
            if wm is not None:
                key = f"geo|{lat:.6f}|{lon:.6f}|{GEO_RADIUS_M.get(poi['category'], 300)}"
                raw = wm_cache.get(key)
                if raw is None:
                    raw = wm.geosearch(lat, lon, GEO_RADIUS_M.get(poi["category"], 300))
                    wm_cache.put(key, raw)
                    stats["api_calls"] += 1
                added += add_candidates(manifest, poi, WikimediaClient.to_candidates(raw, key, poi, "geo", other_pois=all_pois))
                for q in build_queries(poi)[:2]:
                    key = f"text|{q}"
                    raw = wm_cache.get(key)
                    if raw is None:
                        raw = wm.text_search(q)
                        wm_cache.put(key, raw)
                        stats["api_calls"] += 1
                    added += add_candidates(manifest, poi, WikimediaClient.to_candidates(raw, q, poi, "text"))
            if ov is not None:
                for q in build_queries(poi):
                    raw = ov_cache.get(q)
                    if raw is None:
                        raw = ov.search(q)
                        ov_cache.put(q, raw)
                        stats["api_calls"] += 1
                    added += add_candidates(manifest, poi, OpenverseClient.to_candidates(raw, q, poi))
        except Exception as e:  # keep going, the cache makes a rerun cheap
            stats["errors"] += 1
            print(f"  [WARN] {poi['name']}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        stats["pois"] += 1
        stats["added"] += added
        if i % 10 == 0 or i == len(pois):
            print(f"[search] {i}/{len(pois)} POIs | +{stats['added']} candidates | api={stats['api_calls']} err={stats['errors']}", flush=True)
            save_manifest(manifest)
    save_manifest(manifest)
    return stats


def plan_serpapi(pois: Sequence[Dict[str, Any]], manifest: Dict[str, Dict[str, Any]], budget: int,
                 target: int = TARGET_PER_POI, already: Optional[set] = None) -> List[Tuple[Dict[str, Any], str]]:
    """POIs below `target` kept photos, core tier first then fewest photos; 1 query each."""
    kept = kept_count_by_poi(manifest)
    already = already or set()
    short = [p for p in pois if kept.get(p["poi_id"], 0) < target and serpapi_query_for(p) not in already]
    short.sort(key=lambda p: (0 if p.get("tier") == "core" else 1, kept.get(p["poi_id"], 0), p["name"]))
    return [(p, serpapi_query_for(p)) for p in short[:max(0, budget)]]


def search_serpapi(pois: Sequence[Dict[str, Any]], manifest: Dict[str, Dict[str, Any]], env: Dict[str, str],
                   budget: int, dry_run: bool, cache_dir: str = CACHE_DIR) -> Dict[str, Any]:
    """Replay EVERY cached SerpApi answer for free, then spend at most `budget` NEW paid
    queries on POIs still short of photos. budget=0 (default) never calls the API."""
    cache = JsonCache(os.path.join(cache_dir, "queries", "serpapi.json"))
    replay = [(p, serpapi_query_for(p)) for p in pois if cache.get(serpapi_query_for(p)) is not None]
    new_plan = plan_serpapi(pois, manifest, budget, already={q for _, q in replay})
    if dry_run:
        for p, q in new_plan:
            print(f"  [dry-run NEW PAID] {q}   (kept={kept_count_by_poi(manifest).get(p['poi_id'], 0)}, tier={p.get('tier')})")
        return {"replay_cached": len(replay), "planned_new_paid": len(new_plan)}
    stats = {"replay_cached": 0, "paid_calls": 0, "added": 0}
    for p, q in replay:
        stats["added"] += add_candidates(manifest, p, SerpApiClient.to_candidates(cache.get(q), q, p))
        stats["replay_cached"] += 1
    if new_plan:
        key = env.get("SERPAPI_API_KEY") or env.get("SERPAPI_KEY") or ""
        if not key:
            raise SystemExit("SERPAPI_API_KEY missing in .env")
        cli = SerpApiClient(key)
        left = int(cli.account().get("total_searches_left") or 0)
        stats["searches_left_before"] = left
        for p, q in new_plan:
            if stats["paid_calls"] >= min(budget, left):
                print("[serpapi] paid budget / account quota reached — stopping", flush=True)
                break
            raw = cli.google_images(q)
            cache.put(q, raw)
            stats["paid_calls"] += 1
            stats["added"] += add_candidates(manifest, p, SerpApiClient.to_candidates(raw, q, p))
        stats["searches_left_after"] = int(cli.account().get("total_searches_left") or 0)
    save_manifest(manifest)
    return stats


# ------------------------------------------------------------------------------
# download
# ------------------------------------------------------------------------------
def compute_dhash(img: Any, hash_size: int = 8) -> str:
    from PIL import Image
    g = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    px = list(g.tobytes())
    bits = 0
    for r in range(hash_size):
        for c in range(hash_size):
            bits = (bits << 1) | (1 if px[r * (hash_size + 1) + c] > px[r * (hash_size + 1) + c + 1] else 0)
    return f"{bits:0{hash_size * hash_size // 4}x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def normalize_image_bytes(raw: bytes) -> Tuple[Optional[bytes], Optional[Any], str]:
    """Decode, EXIF-rotate, drop metadata, resize to MAX_SIDE, re-encode JPEG."""
    from PIL import Image, ImageOps
    try:
        im = Image.open(io.BytesIO(raw))
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return None, None, "decode_failed"
    if min(im.size) < MIN_SHORT_SIDE:
        return None, None, "too_small"
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88, optimize=True)
    return buf.getvalue(), im, ""


def _fetch_bytes(url: str, ua: str, timeout: int = 25) -> bytes:
    headers = {"User-Agent": ua or "Mozilla/5.0", "Accept": "image/*,*/*;q=0.8"}
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
                data = r.read(15 * 1024 * 1024)
            return data
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < 2:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def download_all(manifest: Dict[str, Dict[str, Any]], env: Dict[str, str], cache_dir: str = CACHE_DIR,
                 workers: int = 6, fetch: Optional[Callable[[str], bytes]] = None,
                 only_pois: Optional[set] = None) -> Dict[str, int]:
    ua = env.get("WIKIMEDIA_USER_AGENT") or ""
    fetch = fetch or (lambda u: _fetch_bytes(u, ua))
    todo = [r for r in manifest.values() if r.get("status") == "candidate" and not r.get("file")
            and (only_pois is None or r["poi_id"] in only_pois)]
    img_root = os.path.join(cache_dir, "images")
    stats = {"todo": len(todo), "ok": 0, "failed": 0, "too_small": 0}
    lock = threading.Lock()
    host_lock: Dict[str, threading.Lock] = {}

    def _one(r: Dict[str, Any]) -> None:
        rel0 = os.path.join(r["venue_slug"], f"{r['cand_id']}.jpg").replace("\\", "/")
        dst0 = os.path.join(img_root, rel0)
        if os.path.exists(dst0):  # already fetched in an earlier run
            from PIL import Image
            with open(dst0, "rb") as f:
                jpg0 = f.read()
            im0 = Image.open(io.BytesIO(jpg0)).convert("RGB")
            with lock:
                r["file"], r["sha256"], r["dhash"] = rel0, hashlib.sha256(jpg0).hexdigest(), compute_dhash(im0)
                r["width"], r["height"] = im0.size
                r["status"] = "downloaded"
                stats["ok"] += 1
            return
        host = urllib.parse.urlparse(r["url"]).netloc
        with lock:
            hl = host_lock.setdefault(host, threading.Lock())
        try:
            if "wikimedia.org" in host:  # be gentle with Wikimedia: one request at a time
                with hl:
                    raw = fetch(r["url"])
                    time.sleep(0.3)
            else:
                raw = fetch(r["url"])
            jpg, im, why = normalize_image_bytes(raw)
        except Exception as e:
            jpg, im, why = None, None, f"download_failed:{type(e).__name__}"
        with lock:
            if jpg is None:
                r["status"], r["reject_reason"] = "rejected", why
                stats["too_small" if why == "too_small" else "failed"] += 1
                return
            rel = os.path.join(r["venue_slug"], f"{r['cand_id']}.jpg").replace("\\", "/")
            dst = os.path.join(img_root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as f:
                f.write(jpg)
            r["file"], r["sha256"], r["dhash"] = rel, hashlib.sha256(jpg).hexdigest(), compute_dhash(im)
            r["width"], r["height"] = im.size
            r["status"] = "downloaded"
            stats["ok"] += 1
            done = stats["ok"] + stats["failed"] + stats["too_small"]
            if done % 200 == 0:
                print(f"[download] {done}/{len(todo)} ok={stats['ok']} failed={stats['failed']}", flush=True)
                save_manifest(manifest)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_one, todo))
    save_manifest(manifest)
    return stats


# ------------------------------------------------------------------------------
# clean
# ------------------------------------------------------------------------------
def dedup_rows(rows: List[Dict[str, Any]], dhash_threshold: int = 4) -> Tuple[List[Dict[str, Any]], List[Tuple[Dict[str, Any], str]]]:
    """Keep one copy per SHA-256 / near-identical dHash; better source wins."""
    rows = sorted(rows, key=lambda r: (SOURCE_PRIORITY.get(r["source"], 9), r["cand_id"]))
    kept: List[Dict[str, Any]] = []
    dropped: List[Tuple[Dict[str, Any], str]] = []
    seen_sha: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if r["sha256"] in seen_sha:
            dropped.append((r, "dup_sha256"))
            continue
        if any(hamming(r["dhash"], k["dhash"]) <= dhash_threshold for k in kept):
            dropped.append((r, "dup_dhash"))
            continue
        seen_sha[r["sha256"]] = r
        kept.append(r)
    return kept, dropped


def outlier_mask(embs: Any, min_mean_sim: float = 0.45, rel_drop: float = 0.15) -> List[bool]:
    """Per-POI outliers: mean cosine to the other photos far below the POI median."""
    import numpy as np
    n = len(embs)
    if n < 4:
        return [True] * n
    sims = embs @ embs.T
    np.fill_diagonal(sims, np.nan)
    mean = np.nanmean(sims, axis=1)
    med = float(np.median(mean))
    return [bool(m >= min_mean_sim or m >= med - rel_drop) and bool(m >= med - 2 * rel_drop) for m in mean]


class ClipScorer:
    """CLIP ViT-L/14 (offline cache) — batch image embeddings + per-POI prompt scores."""

    def __init__(self):
        import torch
        from src.core.image_encoder import StandaloneImageEncoder
        self.torch = torch
        self.enc = StandaloneImageEncoder(offline=True)
        self.tok = getattr(self.enc.image_processor, "tokenizer", None)

    def embed(self, images: Sequence[Any], batch: int = 16) -> Any:
        import numpy as np
        import torch.nn.functional as F
        out = []
        for i in range(0, len(images), batch):
            px = self.enc.image_processor(images=list(images[i:i + batch]), return_tensors="pt")["pixel_values"].to(self.enc.device)
            with self.torch.inference_mode():
                z = F.normalize(self.enc._extract_clip_projected(px).float(), p=2, dim=-1)
            out.append(z.cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, 768), dtype=np.float32)

    def text(self, prompts: Sequence[str]) -> Any:
        from src.retrieval.poi_text_index import extract_projected_text_features
        t = self.tok(list(prompts), padding=True, truncation=True, max_length=77, return_tensors="pt")
        with self.torch.inference_mode():
            return extract_projected_text_features(self.enc.CLIP, t["input_ids"].to(self.enc.device),
                                                   t["attention_mask"].to(self.enc.device)).cpu().numpy()


def clean_all(manifest: Dict[str, Dict[str, Any]], pois: Sequence[Dict[str, Any]], cache_dir: str = CACHE_DIR,
              scorer: Optional[Any] = None, min_text_sim: float = 0.13,
              only_pois: Optional[set] = None) -> Dict[str, Any]:
    """only_pois: clean just these POIs (adding a POI later). Their photos that duplicate a photo
    already KEPT for another POI are rejected as cross_poi_dup; other POIs are not touched."""
    import numpy as np
    from PIL import Image
    from tools.ingest_tourism_reference_bank import build_quality_prompts, passes_quality_gate

    scorer = scorer or ClipScorer()
    emb_dir = os.path.join(cache_dir, "clip_vitl14")
    os.makedirs(emb_dir, exist_ok=True)
    img_root = os.path.join(cache_dir, "images")
    stats = {"pois": 0, "kept": 0, "dup": 0, "offtopic": 0, "outlier": 0, "cross_poi_dup": 0}
    by_poi: Dict[str, List[Dict[str, Any]]] = {}
    for r in manifest.values():
        if r.get("status") in ("downloaded", "kept") or (r.get("status") == "rejected" and r.get("reject_reason") in ("dup_sha256", "dup_dhash", "offtopic_clip", "outlier", "cross_poi_dup", "geo_only_unnamed")):
            if r.get("file"):
                by_poi.setdefault(r["poi_id"], []).append(r)
    poi_by_id = {p["poi_id"]: p for p in pois}
    other_kept: List[Dict[str, Any]] = []
    if only_pois is not None:
        other_kept = [r for pid, rows in by_poi.items() if pid not in only_pois for r in rows if r.get("status") == "kept"]
        by_poi = {pid: rows for pid, rows in by_poi.items() if pid in only_pois}
    other_sha = {r["sha256"] for r in other_kept}

    # Same file under several POIs: give it to the POI it names most specifically
    # (more matched tokens, place type written in the title); a tie drops it everywhere.
    sha_rows: Dict[str, List[Dict[str, Any]]] = {}
    for pid, rows in by_poi.items():
        for r in rows:
            if r.get("match") == "text":
                sha_rows.setdefault(r["sha256"], []).append(r)
    sha_owner: Dict[str, Optional[str]] = {}
    for sha, rs in sha_rows.items():
        pids = {r["poi_id"] for r in rs}
        if len(pids) == 1:
            continue
        scored = sorted(((ownership_score(r.get("title") or "", poi_by_id[r["poi_id"]]), r["poi_id"])
                         for r in rs if r["poi_id"] in poi_by_id), reverse=True)
        sha_owner[sha] = scored[0][1] if len(scored) == 1 or scored[0][0] > scored[1][0] else None

    for n_done, (pid, rows) in enumerate(sorted(by_poi.items()), 1):
        poi = poi_by_id.get(pid)
        if poi is None:
            continue
        for r in rows:
            r["status"], r["reject_reason"] = "downloaded", ""
        rows_ok = []
        for r in rows:
            if r.get("match") != "text":
                r["status"], r["reject_reason"] = "rejected", "geo_only_unnamed"
                stats["geo_only"] = stats.get("geo_only", 0) + 1
            elif r["sha256"] in sha_owner and sha_owner[r["sha256"]] != pid:
                r["status"], r["reject_reason"] = "rejected", "cross_poi_dup"
                stats["cross_poi_dup"] += 1
            elif other_kept and (r["sha256"] in other_sha or any(
                    hamming(r["dhash"], k["dhash"]) <= 4 for k in other_kept)):
                r["status"], r["reject_reason"] = "rejected", "cross_poi_dup"
                stats["cross_poi_dup"] += 1
            else:
                rows_ok.append(r)
        kept, dropped = dedup_rows(rows_ok)
        for r, why in dropped:
            r["status"], r["reject_reason"] = "rejected", why
            stats["dup"] += 1
        if not kept:
            continue
        cache_npy = os.path.join(emb_dir, f"{poi['venue_slug']}.npz")
        cached = dict(np.load(cache_npy, allow_pickle=False)) if os.path.exists(cache_npy) else {}
        need = [r for r in kept if r["cand_id"] not in cached]
        if need:
            imgs = [Image.open(os.path.join(img_root, r["file"])).convert("RGB") for r in need]
            for r, e in zip(need, scorer.embed(imgs)):
                cached[r["cand_id"]] = e.astype(np.float16)
            np.savez(cache_npy, **cached)
        embs = np.stack([cached[r["cand_id"]].astype(np.float32) for r in kept])
        own, negs = build_quality_prompts(poi)
        t = scorer.text([own] + negs)
        sims = embs @ t.T
        on_topic = []
        for r, s in zip(kept, sims):
            r["clip_own"], r["clip_neg"] = round(float(s[0]), 4), round(float(s[1:].max()) if len(s) > 1 else -1.0, 4)
            # photos whose title names the POI only need to be plausibly on-topic
            if passes_quality_gate(r["clip_own"], r["clip_neg"], min_text_sim=min_text_sim, neg_margin=0.02):
                on_topic.append(r)
            else:
                r["status"], r["reject_reason"] = "rejected", "offtopic_clip"
                stats["offtopic"] += 1
        if on_topic:
            e2 = np.stack([cached[r["cand_id"]].astype(np.float32) for r in on_topic])
            mask = outlier_mask(e2)
            centroid = e2[np.array(mask)].mean(axis=0) if any(mask) else e2.mean(axis=0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
            for r, ok, e in zip(on_topic, mask, e2):
                r["clip_poi_sim"] = round(float(e @ centroid), 4)
                if ok:
                    r["status"] = "kept"
                    stats["kept"] += 1
                else:
                    r["status"], r["reject_reason"] = "rejected", "outlier"
                    stats["outlier"] += 1
        stats["pois"] += 1
        if n_done % 20 == 0:
            print(f"[clean] {n_done}/{len(by_poi)} POIs | kept={stats['kept']}", flush=True)
            save_manifest(manifest)
    save_manifest(manifest)
    return stats


# ------------------------------------------------------------------------------
# split
# ------------------------------------------------------------------------------
def assign_splits(manifest: Dict[str, Dict[str, Any]], min_gallery_for_holdout: int = 10,
                  t1_per_poi: int = 1, val_frac: float = 0.1, t1_two_from: int = 20) -> Dict[str, int]:
    """Per POI: hold out T1 candidates (web photos from a creator/site not used by
    any gallery photo of that POI), then VAL by whole creators, rest = gallery."""
    stats = {"gallery": 0, "val": 0, "t1_candidate": 0}
    by_poi: Dict[str, List[Dict[str, Any]]] = {}
    for r in manifest.values():
        if r.get("status") == "kept":
            r["split"] = ""
            by_poi.setdefault(r["poi_id"], []).append(r)
    for pid, rows in by_poi.items():
        rows.sort(key=lambda r: (SOURCE_PRIORITY.get(r["source"], 9), r["cand_id"]))
        creators: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            creators.setdefault((r.get("creator") or r["cand_id"]).strip().lower(), []).append(r)
        if len(rows) >= min_gallery_for_holdout:
            # T1: prefer single-photo creators from the web (SerpApi) then Openverse
            singles = [g[0] for g in creators.values() if len(g) == 1]
            singles.sort(key=lambda r: (0 if r["source"] == "serpapi" else 1, -(r.get("clip_poi_sim") or 0)))
            n_t1 = t1_per_poi + (1 if len(rows) >= t1_two_from else 0)
            for r in singles[:n_t1]:
                r["split"] = "t1_candidate"
                stats["t1_candidate"] += 1
            # VAL: whole creator groups until ~val_frac of the remaining photos
            target = max(1, int(round(val_frac * len(rows))))
            n_val = 0
            for key in sorted(creators, key=lambda k: (len(creators[k]), k)):
                grp = [r for r in creators[key] if not r["split"]]
                if not grp or n_val + len(grp) > target:
                    continue
                for r in grp:
                    r["split"] = "val"
                n_val += len(grp)
            stats["val"] += n_val
        for r in rows:
            if not r["split"]:
                r["split"] = "gallery"
                stats["gallery"] += 1
    return stats


def ingest_inbox(manifest: Dict[str, Dict[str, Any]], pois: Sequence[Dict[str, Any]], inbox: str = REFERENCE_INBOX,
                 cache_dir: str = CACHE_DIR, only_pois: Optional[set] = None) -> Dict[str, Any]:
    """Photos the team saved by hand into <inbox>/<venue_slug>/ become 'downloaded' candidates
    of that POI (label given by the folder; source = inbox, research use only). Re-running is a
    no-op for files already ingested (same SHA-256 under the same POI). An optional
    <folder>/_sources.csv (file, url, landing_url, title) keeps where each photo came from."""
    by_slug = {p["venue_slug"]: p for p in pois if only_pois is None or p["poi_id"] in only_pois}
    stats: Dict[str, Any] = {"folders": 0, "files": 0, "added": 0, "already": 0, "rejected": 0, "unknown_folders": []}
    if not os.path.isdir(inbox):
        return stats
    have = {(r["poi_id"], r.get("sha256")) for r in manifest.values() if r.get("source") == "inbox"}
    img_root = os.path.join(cache_dir, "images")
    for slug in sorted(os.listdir(inbox)):
        folder = os.path.join(inbox, slug)
        if not os.path.isdir(folder):
            continue
        poi = by_slug.get(slug)
        if poi is None:
            if only_pois is None:
                stats["unknown_folders"].append(slug)
            continue
        stats["folders"] += 1
        prov: Dict[str, Dict[str, str]] = {}
        if os.path.exists(os.path.join(folder, "_sources.csv")):
            with open(os.path.join(folder, "_sources.csv"), "r", encoding="utf-8-sig", newline="") as f:
                prov = {r["file"]: r for r in csv.DictReader(f) if r.get("file")}
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith(_INBOX_EXT):
                continue
            stats["files"] += 1
            with open(os.path.join(folder, fn), "rb") as f:
                jpg, im, why = normalize_image_bytes(f.read())
            if jpg is None:
                stats["rejected"] += 1
                print(f"  [inbox] {slug}/{fn}: {why}", flush=True)
                continue
            sha = hashlib.sha256(jpg).hexdigest()
            if (poi["poi_id"], sha) in have:
                stats["already"] += 1
                continue
            url = f"inbox://{slug}/{fn}"
            cid = cand_id_for(poi["poi_id"], url + "|" + sha)
            src = prov.get(fn, {})
            rel = f"{slug}/{cid}.jpg"
            os.makedirs(os.path.join(img_root, slug), exist_ok=True)
            with open(os.path.join(img_root, rel), "wb") as f:
                f.write(jpg)
            manifest[cid] = {"cand_id": cid, "poi_id": poi["poi_id"], "venue_slug": slug, "source": "inbox",
                             "query": "team_inbox", "url": src.get("url") or url, "landing_url": src.get("landing_url", ""),
                             "title": src.get("title") or poi["name"], "creator": f"inbox:{fn}",
                             "license": "unknown_copyright_research_only" if src.get("url") else "team_supplied_research_only",
                             "width": im.size[0], "height": im.size[1], "match": "text", "status": "downloaded",
                             "reject_reason": "", "file": rel, "sha256": sha, "dhash": compute_dhash(im), "split": ""}
            have.add((poi["poi_id"], sha))
            stats["added"] += 1
    save_manifest(manifest)
    return stats


def assign_gallery_only(manifest: Dict[str, Dict[str, Any]], only_pois: set) -> Dict[str, int]:
    """A POI added after the T1 test set was frozen: every kept photo goes to the gallery
    (no T1 / VAL hold-out, so T1 numbering and the team's confirmations stay unchanged)."""
    stats = {"gallery": 0}
    for r in manifest.values():
        if r["poi_id"] in only_pois:
            if r.get("status") == "kept":
                r["split"] = "gallery"
                stats["gallery"] += 1
            else:
                r["split"] = ""
    return stats


def export_t1(manifest: Dict[str, Dict[str, Any]], pois: Sequence[Dict[str, Any]], cache_dir: str = CACHE_DIR,
              inbox: str = T1_INBOX, out_csv: str = T1_MANIFEST) -> int:
    """Copy T1 candidates to the test inbox and write a manifest the team confirms."""
    poi_by_id = {p["poi_id"]: p for p in pois}
    rows = [r for r in manifest.values() if r.get("split") == "t1_candidate"]
    keep_files = set()
    out = []
    for i, r in enumerate(sorted(rows, key=lambda x: (x["venue_slug"], x["cand_id"])), 1):
        p = poi_by_id[r["poi_id"]]
        dst_rel = f"{p['group'] or 'landmark'}/{r['venue_slug']}/{r['cand_id']}.jpg"
        dst = os.path.join(inbox, dst_rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(cache_dir, "images", r["file"]), dst)
        keep_files.add(os.path.normpath(dst))
        out.append({
            "eval_id": f"LDV5T1_{i:04d}", "group": p["group"], "venue_slug": r["venue_slug"], "poi_id": r["poi_id"],
            "poi_name_ref": p["name"], "gt_category": p["category"], "gt_lat": p["lat"], "gt_lon": p["lon"],
            "fame_tier": p["fame_tier"], "label_confidence": "needs_confirmation", "file_reference": dst_rel,
            "sha256": r["sha256"], "dhash": r["dhash"], "source": r["source"], "source_url": r["landing_url"] or r["url"],
            "license": r["license"],
        })
    # drop stale copies (photos moved back to the gallery by the leak check or a re-split)
    for root, _dirs, files in os.walk(inbox):
        for fn in files:
            fp = os.path.normpath(os.path.join(root, fn))
            if fn.endswith(".jpg") and fp not in keep_files:
                os.remove(fp)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    fields = list(out[0].keys()) if out else ["eval_id"]
    # keep the team's confirmations when re-exporting
    prev = {}
    if os.path.exists(out_csv):
        with open(out_csv, "r", encoding="utf-8", newline="") as f:
            prev = {row.get("sha256"): row.get("label_confidence") for row in csv.DictReader(f)}
    for row in out:
        if prev.get(row["sha256"]) in ("confirmed", "wrong_label"):
            row["label_confidence"] = prev[row["sha256"]]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    return len(out)


def t1_leak_check(manifest: Dict[str, Dict[str, Any]], cache_dir: str = CACHE_DIR, cos_threshold: float = 0.97,
                  dhash_threshold: int = 4) -> Dict[str, Any]:
    """T1 vs every gallery/VAL photo of ALL POIs: dHash and CLIP cosine near-duplicate check.
    Leaking T1 images are moved back into the gallery (they become 'seen' photos)."""
    import numpy as np
    emb_dir = os.path.join(cache_dir, "clip_vitl14")
    embs: Dict[str, Any] = {}
    for fn in os.listdir(emb_dir) if os.path.isdir(emb_dir) else []:
        if fn.endswith(".npz"):
            embs.update({k: v.astype(np.float32) for k, v in np.load(os.path.join(emb_dir, fn)).items()})
    ref = [r for r in manifest.values() if r.get("split") in ("gallery", "val")]
    t1 = [r for r in manifest.values() if r.get("split") == "t1_candidate"]
    ref_ids = [r["cand_id"] for r in ref if r["cand_id"] in embs]
    R = np.stack([embs[c] for c in ref_ids]) if ref_ids else np.zeros((0, 768), np.float32)
    moved = []
    for r in t1:
        leak = any(hamming(r["dhash"], g["dhash"]) <= dhash_threshold for g in ref)
        if not leak and r["cand_id"] in embs and len(R):
            leak = float((R @ embs[r["cand_id"]]).max()) >= cos_threshold
        if leak:
            r["split"] = "gallery"
            moved.append(r["cand_id"])
    return {"t1_checked": len(t1), "moved_back_to_gallery": len(moved), "passed": True}


# ------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------
def coverage_report(manifest: Dict[str, Dict[str, Any]], pois: Sequence[Dict[str, Any]],
                    target: int = TARGET_PER_POI) -> Dict[str, Any]:
    per: Dict[str, Dict[str, Any]] = {}
    for p in pois:
        per[p["poi_id"]] = {"poi_id": p["poi_id"], "venue_slug": p["venue_slug"], "name": p["name"],
                            "category": p["category"], "tier": p["tier"], "fame_tier": p["fame_tier"],
                            "candidates": 0, "kept": 0, "gallery": 0, "val": 0, "t1_candidate": 0,
                            "by_source": {}}
    reasons: Dict[str, int] = {}
    for r in manifest.values():
        e = per.get(r["poi_id"])
        if e is None:
            continue
        e["candidates"] += 1
        if r.get("status") == "kept":
            e["kept"] += 1
            e["by_source"][r["source"]] = e["by_source"].get(r["source"], 0) + 1
            if r.get("split") in ("gallery", "val", "t1_candidate"):
                e[r["split"]] += 1
        elif r.get("status") == "rejected":
            reasons[r.get("reject_reason") or "?"] = reasons.get(r.get("reject_reason") or "?", 0) + 1
    rows = sorted(per.values(), key=lambda e: (e["kept"], e["name"]))

    def _bucket(lo: int, hi: int) -> int:
        return sum(1 for e in rows if lo <= e["kept"] < hi)

    lic: Dict[str, int] = {}
    src: Dict[str, int] = {}
    for r in manifest.values():
        if r.get("status") == "kept":
            lic[r.get("license") or "?"] = lic.get(r.get("license") or "?", 0) + 1
            src[r["source"]] = src.get(r["source"], 0) + 1
    n = len(rows) or 1
    return {
        "num_pois": len(rows), "target_per_poi": target,
        "pois_at_target": sum(1 for e in rows if e["kept"] >= target),
        "pct_pois_at_target": round(100.0 * sum(1 for e in rows if e["kept"] >= target) / n, 2),
        "pois_core_at_target": sum(1 for e in rows if e["kept"] >= target and e["tier"] == "core"),
        "pois_core_total": sum(1 for e in rows if e["tier"] == "core"),
        "buckets": {"0": _bucket(0, 1), "1-4": _bucket(1, 5), "5-9": _bucket(5, 10), "10-14": _bucket(10, 15),
                    "15-29": _bucket(15, 30), "30+": _bucket(30, 10 ** 9)},
        "kept_images_total": sum(e["kept"] for e in rows),
        "kept_by_source": src, "kept_by_license": lic, "reject_reasons": reasons,
        "split_totals": {k: sum(e[k] for e in rows) for k in ("gallery", "val", "t1_candidate")},
        "per_poi": rows,
    }


def support_status(entry: Dict[str, Any], target: int = TARGET_PER_POI,
                   min_long_tail: int = MIN_KEPT_LONG_TAIL) -> Tuple[str, str]:
    """supported | supported_needs_photos | unsupported_few_photos (recomputed on every report,
    so a POI becomes supported again as soon as the team adds enough photos)."""
    k = int(entry["kept"])
    if entry.get("fame_tier") == "long_tail" and k < min_long_tail:
        return "unsupported_few_photos", f"long_tail with {k} < {min_long_tail} clean photos"
    if k < target:
        return "supported_needs_photos", f"{k} < {target} clean photos"
    return "supported", ""


def write_supported(report: Dict[str, Any], out_csv: str = SUPPORTED_CSV) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["poi_id", "venue_slug", "name", "category", "tier", "fame_tier", "kept", "support_status", "reason"])
        for e in sorted(report["per_poi"], key=lambda x: x["venue_slug"]):
            st, why = support_status(e)
            e["support_status"] = st
            counts[st] = counts.get(st, 0) + 1
            w.writerow([e["poi_id"], e["venue_slug"], e["name"], e["category"], e["tier"], e["fame_tier"], e["kept"], st, why])
    return counts


def write_checklist(report: Dict[str, Any], out_csv: str = CHECKLIST_CSV, target: int = TARGET_PER_POI) -> int:
    short = [e for e in report["per_poi"] if e["kept"] < target]
    short.sort(key=lambda e: (0 if e["tier"] == "core" else 1, e["kept"], e["name"]))
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["venue_slug", "name", "category", "tier", "fame_tier", "support_status", "kept_now", "need_more",
                    "inbox_folder", "google_images_search"])
        for e in short:
            w.writerow([e["venue_slug"], e["name"], e["category"], e["tier"], e["fame_tier"],
                        e.get("support_status") or support_status(e)[0], e["kept"],
                        target - e["kept"], f"eval_images/lamdong_reference_inbox/{e['venue_slug']}/",
                        "https://www.google.com/search?tbm=isch&q=" + urllib.parse.quote(e["name"] + " Đà Lạt")])
    return len(short)


# ------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Lam Dong V5 POI reference gallery collector")
    ap.add_argument("cmd", choices=["search", "download", "clean", "split", "report", "assign-gallery", "ingest-inbox"])
    ap.add_argument("--poi-ids", default="", help="comma list: search / download / clean / assign-gallery only these POIs")
    ap.add_argument("--sources", default="openverse,wikimedia")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-serpapi", type=int, default=0)
    ap.add_argument("--limit-pois", type=int, default=0)
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    args = ap.parse_args(argv)

    env = load_env()
    pois = load_master()
    all_pois = list(pois)
    if args.limit_pois:
        pois = pois[: args.limit_pois]
    only = {p.strip() for p in args.poi_ids.split(",") if p.strip()} or None
    if only:
        unknown = only - {p["poi_id"] for p in all_pois}
        if unknown:
            raise SystemExit(f"unknown poi_id(s): {sorted(unknown)}")
        pois = [p for p in pois if p["poi_id"] in only]
        if args.cmd == "split":
            raise SystemExit("split re-assigns every POI (and renumbers T1): use assign-gallery with --poi-ids")
    manifest = load_manifest()
    t0 = time.time()

    if args.cmd == "search":
        srcs = [s.strip() for s in args.sources.split(",") if s.strip()]
        if "serpapi" in srcs:
            res = search_serpapi(pois, manifest, env, budget=args.max_serpapi, dry_run=args.dry_run, cache_dir=args.cache_dir)
        else:
            res = search_free_sources(pois, manifest, srcs, env, cache_dir=args.cache_dir, all_pois=all_pois)
    elif args.cmd == "download":
        res = download_all(manifest, env, cache_dir=args.cache_dir, only_pois=only)
    elif args.cmd == "clean":
        res = clean_all(manifest, all_pois if only else pois, cache_dir=args.cache_dir, only_pois=only)
    elif args.cmd == "ingest-inbox":
        res = ingest_inbox(manifest, all_pois, cache_dir=args.cache_dir, only_pois=only)
    elif args.cmd == "assign-gallery":
        if not only:
            raise SystemExit("assign-gallery needs --poi-ids")
        res = assign_gallery_only(manifest, only)
        save_manifest(manifest)
    elif args.cmd == "split":
        res = assign_splits(manifest)
        res["leak_check"] = t1_leak_check(manifest, cache_dir=args.cache_dir)
        save_manifest(manifest)
        res["t1_exported"] = export_t1(manifest, pois, cache_dir=args.cache_dir)
    else:
        rep = coverage_report(manifest, pois)
        rep["support_status_counts"] = write_supported(rep)
        rep["supported_pois"] = sum(v for k, v in rep["support_status_counts"].items() if k.startswith("supported"))
        with open(COVERAGE_JSON, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        rep_short = {k: v for k, v in rep.items() if k != "per_poi"}
        rep_short["checklist_rows"] = write_checklist(rep)
        res = rep_short
    res = dict(res, elapsed_s=round(time.time() - t0, 1))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
