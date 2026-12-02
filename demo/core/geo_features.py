# -*- coding: utf-8 -*-
"""Giải quyết tọa độ Hà Nội (cache OSM, ward centroid, Nominatim tùy chọn) và tính khoảng cách POI."""

from __future__ import annotations

import json
import math
import re
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.neighbors import BallTree

from d_enrich import CENTER_LAT, CENTER_LON, DISTRICT_COORDS, HANOI_BBOX, haversine
from listing_parser import strip_accents

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POI_CACHE = ROOT / "data/hanoi_osm_poi_cache.json"
DEFAULT_GEOCACHE = ROOT / "data/hanoi_osm_street_geocache.csv"
DEFAULT_STREET_GAZETTEER = ROOT / "data/street_gazetteer.csv"
DEFAULT_WARD_CENTROIDS = ROOT / "data/ward_centroids.json"

# Mở rộng tên viết tắt / biệt danh dự án phổ biến -> cụm đường/địa chỉ chuẩn để tăng tỷ lệ định vị chính xác
_LANDMARK_ALIASES: list[tuple[str, str, str | None]] = [
    ("vin co loa", "Đông Hội, Đông Anh", "Đông Anh"),
    ("vinhomes co loa", "Đông Hội, Đông Anh", "Đông Anh"),
    ("global gate", "Đông Hội, Đông Anh", "Đông Anh"),
    ("eco green", "Đường Nguyễn Xiển, Tân Triều, Thanh Trì", "Thanh Trì"),
    ("an binh city", "232 Phạm Văn Đồng, Cổ Nhuế 1, Bắc Từ Liêm", "Bắc Từ Liêm"),
    ("thang long number one", "1 Đại lộ Thăng Long, Trung Hòa, Cầu Giấy", "Cầu Giấy"),
    ("nam do complex", "609 Trương Định, Giáp Bát, Hoàng Mai", "Hoàng Mai"),
    ("kdt thanh ha", "Khu đô thị Thanh Hà, Kiến Hưng, Hà Đông", "Hà Đông"),
    ("khu do thi thanh ha", "Khu đô thị Thanh Hà, Kiến Hưng, Hà Đông", "Hà Đông"),
    ("thanh ha", "Khu đô thị Thanh Hà, Kiến Hưng, Hà Đông", "Hà Đông"),
    ("toa hh02a", "Khu đô thị Thanh Hà, Kiến Hưng, Hà Đông", "Hà Đông"),
    ("tan tay do", "Khu đô thị Tân Tây Đô, Đan Phượng", "Đan Phượng"),
    ("van khe", "Khu đô thị Văn Khê, La Khê, Hà Đông", "Hà Đông"),
    ("xa la", "Khu đô thị Xa La, Phùng Hưng, Phúc La, Hà Đông", "Hà Đông"),
    ("linh dam", "Khu đô thị Linh Đàm, Đại Kim, Hoàng Mai", "Hoàng Mai"),
    ("dinh cong", "Khu đô thị Định Công, Hoàng Mai", "Hoàng Mai"),
    ("trung yen", "Khu đô thị Trung Yên, Trung Hòa, Cầu Giấy", "Cầu Giấy"),
    ("nam trung yen", "Khu đô thị Nam Trung Yên, Nguyễn Chánh, Cầu Giấy", "Cầu Giấy"),
    ("ha noi paragon", "86 Duy Tân, Dịch Vọng Hậu, Cầu Giấy", "Cầu Giấy"),
    ("masteri west heights", "Tây Mỗ, Nam Từ Liêm", "Nam Từ Liêm"),
    ("the sola park", "Tây Mỗ, Nam Từ Liêm", "Nam Từ Liêm"),
    ("the zurich", "Đa Tốn, Gia Lâm", "Gia Lâm"),
    ("the pavilion", "Dương Xá, Gia Lâm", "Gia Lâm"),
    ("vinhomes skylake", "Phạm Hùng, Mỹ Đình 1, Nam Từ Liêm", "Nam Từ Liêm"),
    ("golden field", "24 Nguyễn Cơ Thạch, Cầu Diễn, Nam Từ Liêm", "Nam Từ Liêm"),
    ("feliz home", "Hoàng Văn Thụ, Hoàng Mai", "Hoàng Mai"),
    ("17t hoang dao thuy", "Hoàng Đạo Thúy, Trung Hòa, Cầu Giấy", "Cầu Giấy"),
    ("18t1 le van luong", "Lê Văn Lương, Nhân Chính, Thanh Xuân", "Thanh Xuân"),
    ("ngoai giao doan", "Xuân Đỉnh, Bắc Từ Liêm", "Bắc Từ Liêm"),
]

_PREFIX_STRIP = re.compile(
    r"^(?:dự án|khu đô thị|kđt|chung cư|tòa nhà|tòa|cc|đường|phố|ngõ|số)\s+",
    re.IGNORECASE,
)
_NOISE_WORDS = re.compile(
    r"\b(?:chính chủ|cần bán|rao bán|bán gấp|bán nhanh|bán|căn hộ|chung cư|tập thể|"
    r"diện tích|dt|phòng ngủ|vệ sinh|nội thất|full đồ|full|cao cấp|cơ bản|"
    r"sổ đỏ|sổ hồng|sang tên|tầng|hướng|ban công|lô góc|giá tốt|siêu phẩm|"
    r"hà nội|việt nam|quận|huyện|thị xã|phường|xã|thị trấn)\b",
    re.IGNORECASE,
)


def _clean_place(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).strip().casefold()
    s = re.sub(r"^\d+[a-zA-Z]?$", "", s).strip()
    while True:
        nxt = _PREFIX_STRIP.sub("", s).strip()
        if nxt == s:
            break
        s = nxt
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _clean_query(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).strip().casefold()
    s = _NOISE_WORDS.sub(" ", s)
    s = re.sub(r"\b\d+(?:[.,]\d+)?\s*(?:m2|m²|m|pn|wc|vs|ngủ)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class HanoiGeoEngine:
    """Công cụ định vị tọa độ và tính khoảng cách tới tiện ích OpenStreetMap tại Hà Nội."""

    def __init__(
        self,
        poi_cache_path: Path = DEFAULT_POI_CACHE,
        geocache_path: Path = DEFAULT_GEOCACHE,
        street_gazetteer_path: Path = DEFAULT_STREET_GAZETTEER,
        ward_centroids_path: Path = DEFAULT_WARD_CENTROIDS,
    ):
        self.poi_cache_path = Path(poi_cache_path)
        self.geocache_path = Path(geocache_path)
        self.street_gazetteer_path = Path(street_gazetteer_path)
        self.ward_centroids_path = Path(ward_centroids_path)
        self._nominatim_mem: dict[str, tuple[float, float, str] | None] = {}

        self._load_pois()
        self._load_geocache()
        self._load_ward_centroids()

    def _load_pois(self) -> None:
        raw = json.loads(self.poi_cache_path.read_text(encoding="utf-8"))
        self.pois: dict[str, list[tuple[float, float, str]]] = {}
        self.trees: dict[str, BallTree] = {}
        self.poi_counts: dict[str, int] = {}
        default_names = {
            "metro": "Ga đường sắt đô thị",
            "school": "Trường học (OSM)",
            "park": "Công viên (OSM)",
        }
        for kind in ("metro", "school", "park"):
            entries = [
                (float(item[0]), float(item[1]), (str(item[2]).strip() if len(item) > 2 and item[2] else default_names[kind]))
                for item in raw.get(kind, [])
            ]
            self.pois[kind] = entries
            self.poi_counts[kind] = len(entries)
            coords = np.radians(np.array([(p[0], p[1]) for p in entries], dtype=float))
            self.trees[kind] = BallTree(coords, metric="haversine")

    def _load_geocache(self) -> None:
        self.geo_entries: list[dict[str, Any]] = []
        if not self.geocache_path.exists():
            return
        df = pd.read_csv(self.geocache_path, encoding="utf-8-sig")
        seen_keys: set[str] = set()
        for row in df.itertuples(index=False):
            if not (np.isfinite(row.lat) and np.isfinite(row.lon)):
                continue
            key_str = str(row.key)
            if key_str in seen_keys or " | " not in key_str:
                continue
            seen_keys.add(key_str)
            addr_raw, dist_raw = key_str.rsplit(" | ", 1)
            parts = [p.strip() for p in addr_raw.split(",") if p.strip()]
            # Trích các cụm đặc trưng (tên dự án / tên đường), bỏ phần tỉnh/quận ở cuối.
            candidates: list[str] = []
            for idx, part in enumerate(parts):
                p_low = part.casefold()
                if "hà nội" in p_low or p_low == dist_raw.casefold():
                    continue
                if re.match(r"^(?:quận|huyện|thị xã)\s+", p_low):
                    continue
                is_ward = bool(re.match(r"^(?:phường|p\.|xã|x\.|thị trấn|tt\.)\s+", p_low))
                base_w = 0.72 if is_ward else (1.0 if idx == 0 else 0.92)
                cleaned = _clean_place(part)
                if len(cleaned) >= 4 and not cleaned.isdigit():
                    candidates.append((cleaned, strip_accents(cleaned), base_w))
                if not is_ward and any(sep in part for sep in ("-", "–", "/")):
                    for sub_raw in re.split(r"[\-–/]", part):
                        sub_clean = _clean_place(sub_raw)
                        if len(sub_clean) >= 5 and len(sub_clean.split()) >= 2 and not sub_clean.isdigit():
                            candidates.append((sub_clean, strip_accents(sub_clean), base_w * 0.99))
            self.geo_entries.append({
                "label": addr_raw.strip(" .,"),
                "district": dist_raw.strip(),
                "lat": float(row.lat),
                "lon": float(row.lon),
                "candidates": candidates,
            })

        # Bổ sung chỉ mục tên đường/ngõ/phường từ street_gazetteer.csv
        if self.street_gazetteer_path.exists():
            from ward_table_2025 import _OLD_TO_NEW, norm as norm_w

            sg = pd.read_csv(self.street_gazetteer_path, encoding="utf-8-sig")
            for row in sg.itertuples(index=False):
                if not (np.isfinite(row.lat) and np.isfinite(row.lon)):
                    continue
                addr_raw = str(row.Address).strip(" .,")
                dist_raw = str(row.District).strip()
                sig = f"{addr_raw.casefold()}|{dist_raw.casefold()}"
                if not addr_raw or sig in seen_keys:
                    continue
                seen_keys.add(sig)
                parts = [p.strip() for p in addr_raw.split(",") if p.strip()]
                candidates = []
                for idx, part in enumerate(parts):
                    cleaned = _clean_place(part)
                    if len(cleaned) >= 4 and not cleaned.isdigit():
                        is_ward_only = norm_w(part) in _OLD_TO_NEW
                        base_w = 0.72 if is_ward_only else (0.89 if idx == 0 else 0.78)
                        candidates.append((cleaned, strip_accents(cleaned), base_w))
                if candidates:
                    self.geo_entries.append({
                        "label": f"{addr_raw}, {dist_raw}",
                        "district": dist_raw,
                        "lat": float(row.lat),
                        "lon": float(row.lon),
                        "candidates": candidates,
                    })

    def _load_ward_centroids(self) -> None:
        self.ward_centroids: dict[tuple[str, str], tuple[float, float]] = {}
        if self.ward_centroids_path.exists():
            data = json.loads(self.ward_centroids_path.read_text(encoding="utf-8"))
            for item in data:
                self.ward_centroids[(item["district"].casefold(), item["ward"].casefold())] = (
                    float(item["lat"]),
                    float(item["lon"]),
                )

    def suggest_places(self, query: str = "", district: str | None = None, limit: int = 12) -> list[dict[str, Any]]:
        """Gợi ý địa chỉ/dự án từ geocache để hỗ trợ chọn nhanh trên UI."""
        q = _clean_query(query)
        q_asc = strip_accents(q)
        scored: list[tuple[float, dict[str, Any]]] = []
        seen_labels: set[str] = set()
        for entry in self.geo_entries:
            if district and entry["district"].casefold() != district.casefold():
                continue
            label_norm = strip_accents(entry["label"].casefold())
            if label_norm in seen_labels:
                continue
            if not q:
                seen_labels.add(label_norm)
                scored.append((1.0, entry))
                if len(scored) >= limit:
                    break
                continue
            if q_asc in label_norm:
                score = 100.0 - len(label_norm) * 0.01
            else:
                score = float(fuzz.token_set_ratio(q_asc, label_norm))
            if score >= 62.0:
                seen_labels.add(label_norm)
                scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "label": e["label"],
                "district": e["district"],
                "lat": e["lat"],
                "lon": e["lon"],
            }
            for _, e in scored[:limit]
        ]

    def match_geocache(self, query_text: str, district: str | None = None) -> dict[str, Any] | None:
        q_uni = _clean_query(query_text)
        q_asc = strip_accents(q_uni)
        if not q_asc or len(q_asc) < 3:
            return None

        best_score = 0.0
        best_entry: dict[str, Any] | None = None
        for entry in self.geo_entries:
            if district and entry["district"].casefold() != district.casefold():
                continue
            entry_score = 0.0
            for c_uni, c_asc, weight in entry["candidates"]:
                if len(c_asc) < 4:
                    continue
                # Khớp chính xác cụm tên dự án/đường nằm trong câu tin rao
                if re.search(rf"(?<![a-z0-9]){re.escape(c_asc)}(?![a-z0-9])", q_asc):
                    token_bonus = min(len(c_asc.split()) * 4.5, 18.0)
                    sc = (88.0 + token_bonus) * weight
                else:
                    # Khớp cụm con trong tên dự án ghép dấu gạch (vd: "The Sapphire - Vinhomes Smart City")
                    sub_matched = False
                    for sub in re.split(r"[\-–/]", c_asc):
                        sub = sub.strip()
                        if len(sub) >= 6 and len(sub.split()) >= 2 and re.search(
                            rf"(?<![a-z0-9]){re.escape(sub)}(?![a-z0-9])", q_asc
                        ):
                            token_bonus = min(len(sub.split()) * 4.5, 18.0)
                            sc = (87.0 + token_bonus) * weight
                            sub_matched = True
                            break
                    if not sub_matched:
                        # So khớp mờ khi câu truy vấn ngắn (địa chỉ nhập trực tiếp)
                        c_tokens = set(c_asc.split())
                        q_tokens = set(q_asc.split())
                        overlap = c_tokens & q_tokens
                        if not overlap:
                            continue
                        # Yêu cầu ít nhất 1 từ khớp có nghĩa (tránh khớp nhầm chỉ vì từ ngắn)
                        if max(len(t) for t in overlap) < 3 or (len(c_tokens) >= 2 and len(overlap) < 2 and len(q_tokens) >= 4):
                            continue
                        sc = fuzz.token_set_ratio(c_asc, q_asc) * weight * 0.90
                if sc > entry_score:
                    entry_score = sc
            if entry_score > best_score:
                best_score = entry_score
                best_entry = entry

        if best_entry is not None and best_score >= 76.0:
            return {
                "lat": best_entry["lat"],
                "lon": best_entry["lon"],
                "district": best_entry["district"],
                "matched_label": best_entry["label"],
                "score": round(best_score, 1),
            }
        return None

    def _nominatim_single(self, query: str, district: str | None = None) -> dict[str, Any] | None:
        cache_key = f"{query.casefold()}|{district or ''}"
        if cache_key in self._nominatim_mem:
            hit = self._nominatim_mem[cache_key]
            return None if hit is None else {"lat": hit[0], "lon": hit[1], "matched_label": hit[2]}
        url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode({
            "q": query,
            "format": "jsonv2",
            "limit": 1,
            "countrycodes": "vn",
        })
        req = urllib.request.Request(url, headers={"User-Agent": "hanoi_apt_valuation_demo/1.0"})
        s, w, n, e = HANOI_BBOX
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                rows = json.load(resp)
            if rows:
                la, lo = float(rows[0]["lat"]), float(rows[0]["lon"])
                label = str(rows[0].get("display_name", query))
                dc = DISTRICT_COORDS.get(district) if district else None
                if s <= la <= n and w <= lo <= e and (dc is None or haversine(la, lo, *dc) <= 18):
                    self._nominatim_mem[cache_key] = (la, lo, label)
                    return {"lat": la, "lon": lo, "matched_label": label}
        except Exception:  # noqa: BLE001
            pass
        self._nominatim_mem[cache_key] = None
        return None

    def query_nominatim(self, address_text: str, district: str | None = None) -> dict[str, Any] | None:
        base = address_text.strip(" ,.-")
        if not base:
            return None
        queries: list[str] = []
        if district and district.casefold() not in base.casefold():
            queries.append(f"{base}, {district}, Hà Nội, Việt Nam")
        queries.append(f"{base}, Hà Nội, Việt Nam")
        # Thử trích cụm số nhà + tên đường (VD: "360 Giải Phóng", "106 Hoàng Quốc Việt", "Đường Lê Văn Lương")
        parts = [p.strip() for p in base.split(",") if p.strip()]
        if parts:
            m_st = re.search(
                r"(?:\b\d+[a-zA-Z]?\s+|\b(?:đường|phố|ngõ)\s+)[^\d,]{3,45}",
                parts[0],
                re.IGNORECASE,
            )
            if m_st:
                st = m_st.group(0).strip()
                if district:
                    queries.append(f"{st}, {district}, Hà Nội, Việt Nam")
                queries.append(f"{st}, Hà Nội, Việt Nam")

        seen: set[str] = set()
        for q in queries:
            ql = q.casefold()
            if ql in seen:
                continue
            seen.add(ql)
            res = self._nominatim_single(q, district=district)
            if res is not None:
                return res
        return None

    def compute_spatial_features(self, lat: float, lon: float) -> dict[str, Any]:
        """Tính 4 đặc trưng khoảng cách chuẩn (km) và thông tin POI gần nhất."""
        pt_rad = np.radians([[lat, lon]])
        dist_center = round(haversine(lat, lon, CENTER_LAT, CENTER_LON), 4)
        out: dict[str, Any] = {"dist_center_km": dist_center}
        for kind in ("metro", "school", "park"):
            d, idx = self.trees[kind].query(pt_rad, k=1)
            dist_km = round(float(d[0, 0]) * 6371.0, 4)
            p_lat, p_lon, p_name = self.pois[kind][int(idx[0, 0])]
            out[f"dist_{kind}_km"] = dist_km
            out[f"nearest_{kind}"] = {
                "name": p_name,
                "lat": p_lat,
                "lon": p_lon,
                "dist_km": dist_km,
            }
        return out

    def _expand_alias(self, query_text: str, district: str | None) -> tuple[str, str | None]:
        q_asc = strip_accents(_clean_query(query_text))
        for alias_key, expanded_addr, alias_dist in _LANDMARK_ALIASES:
            if re.search(rf"(?<![a-z0-9]){re.escape(alias_key)}(?![a-z0-9])", q_asc):
                return f"{query_text}, {expanded_addr}", district or alias_dist
        return query_text, district

    def resolve_location(
        self,
        address_text: str = "",
        district: str | None = None,
        ward_raw: str | None = None,
        ward_2025: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        use_nominatim: bool = False,
    ) -> dict[str, Any]:
        """Xác định tọa độ (lat, lon), độ chính xác vị trí và khoảng cách tới OSM POI."""
        s, w, n, e = HANOI_BBOX
        if lat is not None and lon is not None and np.isfinite(lat) and np.isfinite(lon):
            la, lo = float(lat), float(lon)
            if s <= la <= n and w <= lo <= e:
                spatial = self.compute_spatial_features(la, lo)
                return {
                    "lat": round(la, 6),
                    "lon": round(lo, 6),
                    "district": district,
                    "geo_level": "map_pin",
                    "geo_level_label": "Ghim trực tiếp trên bản đồ",
                    "matched_label": address_text or (f"Tọa độ ({la:.5f}, {lo:.5f})"),
                    **spatial,
                }

        expanded_text, district = self._expand_alias(address_text, district)

        # 1. Thử khớp từ local OSM street/project geocache
        hit = self.match_geocache(expanded_text, district=district)
        if hit is not None:
            resolved_district = district or hit["district"]
            spatial = self.compute_spatial_features(hit["lat"], hit["lon"])
            return {
                "lat": round(hit["lat"], 6),
                "lon": round(hit["lon"], 6),
                "district": resolved_district,
                "geo_level": "osm_street_cache",
                "geo_level_label": f"Khớp dự án/đường từ OSM geocache (độ tin cậy {hit['score']}%)",
                "matched_label": hit["matched_label"],
                **spatial,
            }

        # 2. Thử truy vấn trực tiếp OSM Nominatim nếu người dùng bật tùy chọn trực tuyến
        if use_nominatim and expanded_text.strip():
            nom = self.query_nominatim(expanded_text, district=district)
            if nom is not None:
                spatial = self.compute_spatial_features(nom["lat"], nom["lon"])
                return {
                    "lat": round(nom["lat"], 6),
                    "lon": round(nom["lon"], 6),
                    "district": district,
                    "geo_level": "osm_nominatim",
                    "geo_level_label": "Định vị trực tiếp từ OpenStreetMap Nominatim",
                    "matched_label": nom["matched_label"],
                    **spatial,
                }

        # 3. Rơi về tâm phường/xã từ dữ liệu lịch sử
        if district:
            for w_cand in (ward_raw, ward_2025):
                if w_cand:
                    wc = self.ward_centroids.get((district.casefold(), w_cand.casefold()))
                    if wc is not None:
                        spatial = self.compute_spatial_features(wc[0], wc[1])
                        return {
                            "lat": round(wc[0], 6),
                            "lon": round(wc[1], 6),
                            "district": district,
                            "geo_level": "ward_mean",
                            "geo_level_label": f"Tâm phường/xã ({w_cand}, {district})",
                            "matched_label": f"{w_cand}, {district}, Hà Nội",
                            **spatial,
                        }

        # 4. Rơi về tâm quận/huyện
        if district and district in DISTRICT_COORDS:
            la, lo = DISTRICT_COORDS[district]
            spatial = self.compute_spatial_features(la, lo)
            return {
                "lat": round(la, 6),
                "lon": round(lo, 6),
                "district": district,
                "geo_level": "district",
                "geo_level_label": f"Tâm quận/huyện ({district})",
                "matched_label": f"{district}, Hà Nội",
                **spatial,
            }

        # 5. Mặc định trung tâm Hà Nội (Hồ Hoàn Kiếm)
        spatial = self.compute_spatial_features(CENTER_LAT, CENTER_LON)
        return {
            "lat": CENTER_LAT,
            "lon": CENTER_LON,
            "district": district or "Hoàn Kiếm",
            "geo_level": "hanoi_center",
            "geo_level_label": "Mặc định trung tâm Hà Nội (chưa rõ quận/địa chỉ)",
            "matched_label": "Hồ Hoàn Kiếm, Hà Nội",
            **spatial,
        }
