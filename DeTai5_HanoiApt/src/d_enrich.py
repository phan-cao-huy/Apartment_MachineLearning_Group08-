# -*- coding: utf-8 -*-
"""D.2: chuẩn hóa, khử trùng và làm giàu vị trí của tin rao.

Đầu vào cần có diện tích m² và đơn giá triệu đồng/m². Giữ giờ gốc trong
collected_at. Ghi time_basis=recorded_collection khi có nhật ký thu thập.
Mô hình học giá trị điền thiếu từ phần huấn luyện của từng fold.
Các giá ngoài khoảng 5–500 triệu đồng/m² được đối chiếu với tiêu đề.
Tùy chọn --price-audit lưu các trường hợp đã sửa hoặc cần kiểm tra thêm.

Cần pandas, numpy, scikit-learn và rapidfuzz. Dùng --geocache để tái sử dụng
tọa độ đã tra. --geocoder-domain cần geopy và dịch vụ cho phép tra hàng loạt.
POI lấy từ cache OSM hoặc Overpass. --allow-fallback-pois dùng để thử luồng.
"""
import argparse
from collections import defaultdict
import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ward_table_2025 import canonical_new_name, map_old_to_new  # noqa: E402
from splits import LEGACY_TIME_BASIS, hanoi_times  # noqa: E402

CENTER_LAT, CENTER_LON = 21.0285, 105.8542          # Hồ Hoàn Kiếm
HANOI_BBOX = (20.55, 105.28, 21.40, 106.05)         # nam, tây, bắc, đông
AREA_MIN, AREA_MAX = 15.0, 500.0
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

DISTRICT_COORDS = {
    "Ba Đình": (21.0373, 105.8412), "Hoàn Kiếm": (21.0285, 105.8542), "Đống Đa": (21.0245, 105.8412),
    "Hai Bà Trưng": (21.0063, 105.8600), "Tây Hồ": (21.0658, 105.8275), "Cầu Giấy": (21.0323, 105.7994),
    "Thanh Xuân": (20.9956, 105.8126), "Hoàng Mai": (20.9736, 105.8674), "Long Biên": (21.0431, 105.8954),
    "Nam Từ Liêm": (21.0133, 105.7627), "Bắc Từ Liêm": (21.0657, 105.7557), "Hà Đông": (20.9637, 105.7781),
    "Sơn Tây": (21.1326, 105.5059), "Ba Vì": (21.1618, 105.4078), "Phúc Thọ": (21.1083, 105.5733),
    "Đan Phượng": (21.0836, 105.6594), "Hoài Đức": (21.0392, 105.7101), "Quốc Oai": (20.9867, 105.6300),
    "Thạch Thất": (21.0122, 105.5578), "Chương Mỹ": (20.9192, 105.7161), "Thanh Oai": (20.8897, 105.7736),
    "Thường Tín": (20.8650, 105.8585), "Phú Xuyên": (20.7369, 105.9000), "Ứng Hòa": (20.7247, 105.7861),
    "Mỹ Đức": (20.6697, 105.7047), "Mê Linh": (21.1753, 105.7308), "Gia Lâm": (21.0012, 105.9323),
    "Đông Anh": (21.1292, 105.8449), "Sóc Sơn": (21.2583, 105.8449), "Thanh Trì": (20.9369, 105.8699),
}

# Danh sách DỰ PHÒNG khi không có mạng (chưa kiểm chứng tọa độ; không dùng cho kết quả báo cáo cuối).
FALLBACK_POIS = {
    "metro": [(21.0283, 105.8415), (21.0238, 105.8381), (21.0192, 105.8362), (21.0148, 105.8142),
              (21.0049, 105.8104), (20.9980, 105.8042), (20.9909, 105.7981), (20.9838, 105.7903),
              (20.9700, 105.7792), (20.9645, 105.7733), (20.9580, 105.7673), (20.9519, 105.7644)],
    "school": [(21.0045, 105.8412), (21.0379, 105.7828), (21.0138, 105.8431), (21.0272, 105.8475),
               (21.0414, 105.8481), (21.0379, 105.7850), (21.0442, 105.7840)],
    "park": [(21.0285, 105.8542), (21.0658, 105.8275), (21.0335, 105.8012), (21.0636, 105.7859),
             (21.0442, 105.8035), (20.9674, 105.8846), (20.9659, 105.8278)],
}


# ───────────────────────── tiện ích ─────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def nearest_km(lat, lon, pts):
    """Khoảng cách (km) từ mỗi điểm tới POI gần nhất (BallTree, haversine)."""
    from sklearn.neighbors import BallTree
    pts = np.asarray(pts, dtype=float)
    out = np.full(len(lat), np.nan)
    ok = np.isfinite(lat) & np.isfinite(lon)
    if ok.any() and len(pts):
        tree = BallTree(np.radians(pts), metric="haversine")
        d, _ = tree.query(np.radians(np.c_[lat[ok], lon[ok]]), k=1)
        out[ok] = d[:, 0] * 6371.0
    return out


def norm_title(s):
    s = "" if pd.isna(s) else str(s).lower()
    s = re.sub(r"\d[\d\.\s\*]{6,}", "", s)             # số điện thoại
    return re.sub(r"\s+", " ", s).strip()


_PREFIX = re.compile(r"^(?:Phường|P\.|Xã|X\.|Thị trấn|TT\.)\s*([^,]+)", re.IGNORECASE)


def extract_ward(address, source=None):
    """Hỗ trợ cả 'Đường X, Phường Y, Quận Z' (GitHub/Kaggle) và 'Tên đường, Tên phường' (HuggingFace)."""
    if pd.isna(address):
        return None
    a = str(address).strip()
    for part in a.split(","):
        m = _PREFIX.match(part.strip())
        if m:
            return m.group(1).strip() or None
    if source == "huggingface_vietnam_real_estates" and a.count(",") == 1:
        w = a.split(",")[1].strip()
        return w or None
    return None


# ───────────────────────── 1-3: làm sạch ─────────────────────────
PRICE_REVIEW_LOW, PRICE_REVIEW_HIGH = 5, 500
MAX_CORROBORATED_PRICE = 1000
PRICE_QUOTE = re.compile(
    r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(tỷ|tỉ|ty|triệu)\b"
    r"(?:\s*(/\s*m\s*[2²]))?",
    re.IGNORECASE,
)
NON_SALE_AMOUNT = re.compile(
    r"\b(?:cho thuê|tiền thuê|trả góp|trả trước|đặt cọc|chiết khấu|lãi suất)\b", re.IGNORECASE
)


def review_prices(df, audit=None):
    """Flag implausible prices and repair scale errors with corroborating title quotes."""
    review = ~df["price_per_m2"].between(PRICE_REVIEW_LOW, PRICE_REVIEW_HIGH)
    excluded = []
    entries = []
    for row in df.loc[review, ["Title", "source", "area_m2", "price_per_m2"]].itertuples():
        original = row.price_per_m2
        title = str(row.Title)
        candidates = set()
        if not NON_SALE_AMOUNT.search(title):
            for amount, unit, per_m2 in PRICE_QUOTE.findall(title):
                quote = float(amount.replace(",", ".")) * (1 if unit.casefold() == "triệu" else 1000)
                candidates.add(quote if per_m2 else quote / row.area_m2)
        evidence = next(iter(candidates)) if len(candidates) == 1 else np.nan
        corrected = np.nan
        status = "quarantined"
        if original > 0 and PRICE_REVIEW_LOW <= evidence <= MAX_CORROBORATED_PRICE:
            for exponent in (0, -1, 1, -2, 2, -3, 3, -6, 6):
                scaled = original * 10.0 ** exponent
                if not PRICE_REVIEW_LOW <= scaled <= MAX_CORROBORATED_PRICE:
                    continue
                if abs(scaled - evidence) <= 0.02 * evidence:
                    corrected = scaled
                    df.at[row.Index, "price_per_m2"] = corrected
                    status = "corroborated_high_price" if exponent == 0 else "scale_corrected"
                    break
        if status == "quarantined":
            excluded.append(row.Index)
        entries.append({
            "input_row": row.Index + 1, "source": row.source, "Title": row.Title,
            "area_m2": row.area_m2, "original_price_per_m2": original,
            "title_price_per_m2": evidence, "kept_price_per_m2": corrected, "status": status,
        })
    if audit is not None:
        audit.extend(entries)
    print(f"  Kiểm tra giá ngoài {PRICE_REVIEW_LOW}–{PRICE_REVIEW_HIGH} triệu/m²: "
          f"{len(entries) - len(excluded):,} tin có căn cứ giữ lại, {len(excluded):,} tin đưa vào kiểm tra.")
    return df.drop(index=excluded)


def clean_basic(df, price_audit=None):
    n0 = len(df)
    df = df.copy()
    if "time_basis" not in df:
        df["time_basis"] = LEGACY_TIME_BASIS
    df["time_basis"] = df["time_basis"].fillna(LEGACY_TIME_BASIS)
    df["collected_at"] = hanoi_times(df["collected_at"])
    for column in ("area_m2", "price_per_m2", "bedrooms", "bathrooms"):
        df[column] = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if "price_negotiable" in df:
        flagged = df["price_negotiable"].astype("string").str.strip().str.casefold().isin(["true", "1", "1.0", "yes"])
        df.loc[flagged, "price_per_m2"] = np.nan
    df = df.dropna(subset=["collected_at", "area_m2", "price_per_m2"])
    df = df[(df["price_per_m2"] > 0) & df["area_m2"].between(AREA_MIN, AREA_MAX)].copy()
    print(f"  Bỏ tin thiếu/ngoài khoảng diện tích/không có giá (kể cả 'thỏa thuận'): {n0 - len(df):,}")

    df["District"] = (df["District"].astype("string").str.strip()
                      .str.replace(r"^(?:quận|huyện|thị xã)\s+", "", regex=True, case=False)
                      .replace("", pd.NA).fillna("Unknown"))
    df = review_prices(df, price_audit)
    df["log_price_m2"] = np.log(df["price_per_m2"])
    return df.sort_values("collected_at", kind="stable").reset_index(drop=True)


def drop_near_duplicates(df, sim=85, price_tol=0.01, area_tol=0.5):
    """Loại trùng gần đúng TRONG và GIỮA các nguồn; giữ tin đầu tiên theo thời gian (df đã sort)."""
    try:
        from rapidfuzz import fuzz
    except ImportError as e:                              # bản cũ lặng lẽ bỏ qua -> không còn
        raise SystemExit("Cần rapidfuzz để loại trùng gần đúng: pip install rapidfuzz") from e
    tn = df["Title"].map(norm_title).to_numpy()
    price, area = df["price_per_m2"].to_numpy(float), df["area_m2"].to_numpy(float)
    addresses = df["Address"].map(norm_title).to_numpy()
    raw_wards = df["ward_raw"].fillna("").str.strip().str.casefold().to_numpy()
    wards = df["ward_2025"].fillna("").str.casefold().to_numpy()
    districts = df["District"].str.casefold().to_numpy()
    beds = df["bedrooms"].to_numpy()
    buckets = defaultdict(list)
    exact = set()
    drop = np.zeros(len(df), bool)
    price_width = -np.log1p(-price_tol)
    for i in range(len(df)):
        signature = (districts[i], addresses[i], tn[i], area[i], price[i],
                     beds[i] if np.isfinite(beds[i]) else None)
        if tn[i] and addresses[i] and signature in exact:
            drop[i] = True
            continue
        area_bin = math.floor(area[i] / area_tol)
        price_bin = math.floor(math.log(price[i]) / price_width)
        for da in (-1, 0, 1):
            for dp in (-1, 0, 1):
                for j in buckets.get((districts[i], area_bin + da, price_bin + dp), ()):
                    if wards[i] and wards[j] and wards[i] != wards[j]:
                        continue
                    if np.isfinite(beds[i]) and np.isfinite(beds[j]) and beds[i] != beds[j]:
                        continue
                    if abs(price[i] - price[j]) > price_tol * price[j] or abs(area[i] - area[j]) > area_tol:
                        continue
                    if not tn[i] or not tn[j] or fuzz.ratio(tn[i], tn[j], score_cutoff=sim) < sim:
                        continue
                    same_address = bool(addresses[i]) and addresses[i] == addresses[j]
                    same_ward = (bool(wards[i]) and wards[i] == wards[j]
                                 or bool(raw_wards[i]) and raw_wards[i] == raw_wards[j])
                    if same_address or same_ward or (
                        addresses[i] and addresses[j] and fuzz.ratio(addresses[i], addresses[j], score_cutoff=85) >= 85
                    ):
                        drop[i] = True
                        break
                if drop[i]:
                    break
            if drop[i]:
                break
        if not drop[i]:
            buckets[districts[i], area_bin, price_bin].append(i)
            if tn[i] and addresses[i]:
                exact.add(signature)
    print(f"  Loại trùng gần đúng (trong + giữa nguồn): {int(drop.sum()):,} tin; nguồn bị loại: "
          f"{df.loc[drop, 'source'].value_counts().to_dict()}")
    return df[~drop].reset_index(drop=True)


def add_wards(df):
    if "ward_raw" not in df:
        df["ward_raw"] = None
    df["ward_raw"] = [raw if pd.notna(raw) and str(raw).strip() else extract_ward(address, source)
                      for raw, address, source in zip(df["ward_raw"], df["Address"], df["source"])]
    res = [map_old_to_new(w) if pd.notna(w) else (None, "no_ward") for w in df["ward_raw"]]
    if {"ward_2025", "ward_2025_method"} <= set(df):
        for i, (name, method) in enumerate(zip(df["ward_2025"], df["ward_2025_method"])):
            if isinstance(method, str) and method in {"verified_boundary", "official_address"}:
                canonical = canonical_new_name(name)
                if canonical:
                    res[i] = canonical, method
    df["ward_2025"] = [r[0] for r in res]
    df["ward_2025_method"] = [r[1] for r in res]
    print(f"  Có ward_raw: {df['ward_raw'].notna().mean():.1%} | có ward_2025: {df['ward_2025'].notna().mean():.1%}")
    print(f"  Cách ánh xạ: {df['ward_2025_method'].value_counts(normalize=True).round(3).to_dict()}")
    return df


# ───────────────────────── 4: geocode ─────────────────────────
def geocode_all(df, cache_path, domain=None, max_new=None):
    """Trả về (lat, lon, geo_level) cho từng dòng."""
    street = df["Address"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    keys = (street + " | " + df["District"]).where(street.str.replace(",", "").str.strip() != "", None)
    uniq = [k for k in pd.unique(keys.dropna())]
    cache = {}
    cp = Path(cache_path)
    if cp.exists():
        c = pd.read_csv(cp)
        cache = {r.key: (r.lat, r.lon, getattr(r, "geo_level", "geocoded_address")) for r in c.itertuples()}
    todo = [k for k in uniq if k not in cache]
    print(f"  Địa chỉ duy nhất: {len(uniq):,} | đã có trong cache: {len(uniq) - len(todo):,} | cần geocode: {len(todo):,}")

    if domain and todo:
        from geopy.extra.rate_limiter import RateLimiter
        from geopy.geocoders import Nominatim
        geocode = RateLimiter(Nominatim(domain=domain, user_agent="hanoi_apt_edu_project", timeout=10).geocode,
                              min_delay_seconds=1.1, max_retries=1, error_wait_seconds=5, swallow_exceptions=False)
        s, w, n, e = HANOI_BBOX
        done = 0
        cp.parent.mkdir(parents=True, exist_ok=True)
        for k in todo[:max_new]:
            addr, dist = k.rsplit(" | ", 1)
            lat = lon = np.nan
            loc = geocode(f"{addr}, {dist}, Hà Nội, Việt Nam")
            if loc is not None:
                la, lo = loc.latitude, loc.longitude
                dc = DISTRICT_COORDS.get(dist)
                if s <= la <= n and w <= lo <= e and (dc is None or haversine(la, lo, *dc) <= 20):
                    lat, lon = la, lo
            cache[k] = (lat, lon, "geocoded_address")
            done += 1
            if done % 25 == 0:
                pd.DataFrame([(key, *value) for key, value in cache.items()],
                             columns=["key", "lat", "lon", "geo_level"]).to_csv(cp, index=False)
                print(f"    geocode {done}/{len(todo)}", flush=True)
        pd.DataFrame([(key, *value) for key, value in cache.items()],
                     columns=["key", "lat", "lon", "geo_level"]).to_csv(cp, index=False)

    lat = np.array([cache.get(k, (np.nan, np.nan))[0] if k else np.nan for k in keys], dtype=float)
    lon = np.array([cache.get(k, (np.nan, np.nan))[1] if k else np.nan for k in keys], dtype=float)
    s, w, n, e = HANOI_BBOX
    valid = (s <= lat) & (lat <= n) & (w <= lon) & (lon <= e)
    lat[~valid] = lon[~valid] = np.nan
    level = np.asarray([cache[k][2] if ok else "" for k, ok in zip(keys, valid)], dtype=object)

    # Rơi về trung bình các địa chỉ đã geocode cùng phường (>= 3 điểm), rồi tới tâm quận.
    tmp = pd.DataFrame({"lat": lat, "lon": lon, "w": df["ward_2025"].fillna("").values, "d": df["District"].values})
    unique = tmp[np.isfinite(tmp.lat) & (tmp.w != "")].drop_duplicates()
    g = unique.groupby(["d", "w"]).agg(la=("lat", "mean"), lo=("lon", "mean"), n=("lat", "size"))
    g = g[g.n >= 3]
    for i in np.flatnonzero(~np.isfinite(lat)):
        r = (tmp.d.iat[i], tmp.w.iat[i])
        if r in g.index:
            lat[i], lon[i], level[i] = g.at[r, "la"], g.at[r, "lo"], "ward_mean"
    miss = ~np.isfinite(lat)
    for i in np.flatnonzero(miss):
        if tmp.d.iat[i] in DISTRICT_COORDS:
            lat[i], lon[i] = DISTRICT_COORDS[tmp.d.iat[i]]
            level[i] = "district"
        else:
            level[i] = "unlocated"
    print(f"  Mức chính xác tọa độ: {pd.Series(level).value_counts(normalize=True).round(3).to_dict()}")
    return lat, lon, level


# ───────────────────────── 5: POI từ OpenStreetMap ─────────────────────────
OVERPASS_QUERIES = {
    "metro": '(nwr["railway"="station"]["station"~"subway|light_rail"];nwr["railway"="station"]["subway"="yes"];'
             'nwr["railway"="station"]["light_rail"="yes"];)',
    "school": '(nwr["amenity"="school"];)',
    "park": '(nwr["leisure"="park"];)',
}


def fetch_overpass(kind):
    s, w, n, e = HANOI_BBOX
    q = f"[out:json][timeout:180][bbox:{s},{w},{n},{e}];{OVERPASS_QUERIES[kind]};out center;"
    req = urllib.request.Request(OVERPASS_URL, data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "hanoi_apt_edu_project"})
    with urllib.request.urlopen(req, timeout=240) as r:
        els = json.load(r)["elements"]
    pts = []
    for el in els:
        la = el.get("lat", (el.get("center") or {}).get("lat"))
        lo = el.get("lon", (el.get("center") or {}).get("lon"))
        if la is not None and lo is not None:
            pts.append((la, lo, (el.get("tags") or {}).get("name", "")))
    return pts


def load_pois(cache_path, network=True, allow_fallback=False):
    cp = Path(cache_path)
    data = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {}
    sources = {kind: "osm_cache" for kind in OVERPASS_QUERIES if data.get(kind)}
    if network:
        for kind in OVERPASS_QUERIES:
            if data.get(kind):
                continue
            try:
                data[kind] = fetch_overpass(kind)
                print(f"  Overpass: {kind} = {len(data[kind]):,} điểm")
                if data[kind]:
                    sources[kind] = "osm_overpass"
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    temp = cp.with_suffix(cp.suffix + ".tmp")
                    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                    temp.replace(cp)
                time.sleep(5)
            except Exception as ex:                       # noqa: BLE001
                print(f"  Overpass lỗi ({kind}): {ex}")
    out = {}
    for kind in OVERPASS_QUERIES:
        pts = [(p[0], p[1]) for p in data.get(kind, [])]
        if kind == "metro" and 0 < len(pts) < 10:
            print(f"  CẢNH BÁO: OSM chỉ trả {len(pts)} ga metro (kỳ vọng >= 12) -> kiểm tra thẻ OSM: "
                  f"{[p[2] for p in data[kind]]}")
        if not pts:
            if not allow_fallback:
                raise ValueError(f"Thiếu POI OSM cho {kind}. Cần cache hoặc truy vấn thành công.")
            pts = FALLBACK_POIS[kind]
            sources[kind] = "fallback_hard_coded"
            print(f"  CẢNH BÁO: dùng danh sách dự phòng cho '{kind}' (chưa kiểm chứng) - không dùng cho báo cáo cuối.")
        out[kind] = pts
    print(f"  Nguồn POI: {sources} | số điểm: { {k: len(v) for k, v in out.items()} }")
    return out, sources


# ───────────────────────── main ─────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--input", default=root / "data/processed/hanoi_apt_clean_d1_review.csv")
    ap.add_argument("--output", type=Path, default=root / "data/hanoi_apt_d2_review.csv")
    ap.add_argument("--price-audit", type=Path, help="CSV ghi các tin cần đối chiếu đơn vị giá")
    ap.add_argument("--geocache", default=root / "data/processed/hanoi_osm_street_geocache.csv")
    ap.add_argument("--poi-cache", default=root / "data/processed/hanoi_osm_poi_cache.json")
    ap.add_argument("--no-network", action="store_true")
    ap.add_argument("--allow-fallback-pois", action="store_true", help="chỉ dùng để thử luồng khi thiếu cache OSM")
    ap.add_argument("--geocoder-domain", help="tên máy chủ Nominatim tự quản lý hoặc đã cấp quyền xử lý hàng loạt")
    ap.add_argument("--max-geocode", type=int, default=None, help="giới hạn số địa chỉ geocode mới mỗi lần chạy")
    a = ap.parse_args()
    net = not a.no_network
    if a.geocoder_domain and (a.geocoder_domain.lower().rstrip(".") == "nominatim.openstreetmap.org" or not net):
        ap.error("Hãy dùng dịch vụ geocode được phép chạy hàng loạt hoặc dùng cache.")
    if a.max_geocode is not None and a.max_geocode < 0:
        ap.error("--max-geocode phải không âm")

    print("=" * 60 + "\nD.2 - LÀM SẠCH & LÀM GIÀU\n" + "=" * 60)
    df = pd.read_csv(a.input, encoding="utf-8-sig")
    print(f"Đọc {len(df):,} dòng | nguồn: {df['source'].value_counts().to_dict()}")

    price_audit = []
    print("\n[1] Làm sạch cơ bản"); df = clean_basic(df, price_audit)
    if df.empty:
        raise ValueError("Không còn tin hợp lệ sau bước làm sạch.")
    df["holdout_anchor_at"] = df["collected_at"].max()
    print("\n[2] Trích phường/xã + chuẩn hóa theo sắp xếp 2025"); df = add_wards(df)
    print("\n[3] Loại trùng gần đúng"); df = drop_near_duplicates(df)
    print("\n[4] Geocode"); df["lat"], df["lon"], df["geo_level"] = geocode_all(df, a.geocache, a.geocoder_domain, a.max_geocode)
    print("\n[5] Đặc trưng không gian từ OpenStreetMap")
    pois, poi_src = load_pois(a.poi_cache, net, a.allow_fallback_pois)
    lat, lon = df["lat"].to_numpy(float), df["lon"].to_numpy(float)
    df["dist_center_km"] = nearest_km(lat, lon, [(CENTER_LAT, CENTER_LON)])
    df["dist_metro_km"] = nearest_km(lat, lon, pois["metro"])
    df["dist_school_km"] = nearest_km(lat, lon, pois["school"])
    df["dist_park_km"] = nearest_km(lat, lon, pois["park"])
    for kind, source in poi_src.items():
        df[f"poi_source_{kind}"] = source

    cols = ["Title", "Address", "District", "ward_raw", "ward_2025", "ward_2025_method", "collected_at", "source",
            "area_m2", "price_per_m2", "log_price_m2", "bedrooms", "bathrooms", "has_red_book", "interior_level",
            "lat", "lon", "geo_level", "dist_center_km", "dist_metro_km", "dist_school_km", "dist_park_km",
            "time_basis", "holdout_anchor_at", *[f"poi_source_{kind}" for kind in poi_src]]
    cols.extend(column for column in ("published_at", "dataset_retrieved_at", "collection_recorded_at") if column in df)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(a.output, index=False, encoding="utf-8-sig")
    if a.price_audit is not None:
        a.price_audit.parent.mkdir(parents=True, exist_ok=True)
        columns = ["input_row", "source", "Title", "area_m2", "original_price_per_m2",
                   "title_price_per_m2", "kept_price_per_m2", "status"]
        pd.DataFrame(price_audit, columns=columns).to_csv(a.price_audit, index=False, encoding="utf-8-sig")

    span = df["holdout_anchor_at"].iloc[0] - df["collected_at"].min()
    weeks = df["collected_at"].dt.to_period("W-SUN").nunique()
    print("\n" + "=" * 60 + "\nTỔNG KẾT D.1/D.2\n" + "=" * 60)
    verified = df["time_basis"].eq("recorded_collection").all()
    print(f"  Số tin cuối: {len(df):,} | khoảng ngày quan sát: {span.days} ngày")
    print(f"  Loại mốc thời gian: {df['time_basis'].value_counts().to_dict()}")
    print(f"  Số tuần có tin giữ lại: {weeks}")
    print(f"  Kiểm tra 5.000 tin / 28 ngày thu thập theo metadata: "
          f"{verified and len(df) >= 5000 and span.days >= 28 and weeks >= 4}")
    print(f"  Nguồn: {df['source'].value_counts().to_dict()}")
    print(f"  Tọa độ duy nhất: {df[['lat', 'lon']].drop_duplicates().shape[0]:,} | geo_level: {df['geo_level'].value_counts().to_dict()}")
    print(f"  Đã lưu -> {a.output}")


if __name__ == "__main__":
    main()
