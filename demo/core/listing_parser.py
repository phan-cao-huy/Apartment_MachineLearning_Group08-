# -*- coding: utf-8 -*-
"""Trích xuất đặc trưng căn hộ và thông tin vị trí từ tin rao bán (không cần giá)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from d_enrich import DISTRICT_COORDS, extract_ward
from ward_table_2025 import NEW_TO_OLD, map_old_to_new, norm as norm_ward


def strip_accents(text: str) -> str:
    s = unicodedata.normalize("NFD", text)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    s = unicodedata.normalize("NFKC", str(value)).strip()
    return re.sub(r"\s+", " ", s)


# Danh sách quận/huyện/thị xã Hà Nội sắp xếp theo độ dài giảm dần để khớp tên dài trước.
_DISTRICTS_SORTED = sorted(DISTRICT_COORDS.keys(), key=lambda x: len(x), reverse=True)
_DISTRICT_PATTERNS: list[tuple[str, re.Pattern[str], re.Pattern[str]]] = []
for _d in _DISTRICTS_SORTED:
    _d_low = _d.casefold()
    _d_ascii = strip_accents(_d_low)
    _DISTRICT_PATTERNS.append((
        _d,
        re.compile(rf"(?<![\w]){re.escape(_d_low)}(?![\w])", re.IGNORECASE),
        re.compile(rf"(?<![a-z0-9]){re.escape(_d_ascii)}(?![a-z0-9])", re.IGNORECASE),
    ))

# Bảng ánh xạ các phường/xã phổ biến -> Quận/Huyện cũ (hỗ trợ suy luận quận khi tin không ghi tên quận).
_WARD_TO_DISTRICT_SEED: dict[str, str] = {
    "mễ trì": "Nam Từ Liêm", "mỹ đình 1": "Nam Từ Liêm", "mỹ đình 2": "Nam Từ Liêm", "mỹ đình": "Nam Từ Liêm",
    "tây mỗ": "Nam Từ Liêm", "đại mỗ": "Nam Từ Liêm", "trung văn": "Nam Từ Liêm", "phú đô": "Nam Từ Liêm",
    "cầu diễn": "Nam Từ Liêm", "phương canh": "Nam Từ Liêm", "xuân phương": "Nam Từ Liêm",
    "phú diễn": "Bắc Từ Liêm", "cổ nhuế 1": "Bắc Từ Liêm", "cổ nhuế 2": "Bắc Từ Liêm", "cổ nhuế": "Bắc Từ Liêm",
    "xuân đỉnh": "Bắc Từ Liêm", "xuân tảo": "Bắc Từ Liêm", "minh khai": "Hai Bà Trưng",
    "dịch vọng": "Cầu Giấy", "dịch vọng hậu": "Cầu Giấy", "trung hòa": "Cầu Giấy", "yên hòa": "Cầu Giấy",
    "mai dịch": "Cầu Giấy", "nghĩa tân": "Cầu Giấy", "nghĩa đô": "Cầu Giấy", "quan hoa": "Cầu Giấy",
    "nhân chính": "Thanh Xuân", "thanh xuân trung": "Thanh Xuân", "thanh xuân bắc": "Thanh Xuân",
    "thanh xuân nam": "Thanh Xuân", "hạ đình": "Thanh Xuân", "khương trung": "Thanh Xuân",
    "khương mai": "Thanh Xuân", "khương đình": "Thanh Xuân", "thượng đình": "Thanh Xuân",
    "liễu giai": "Ba Đình", "ngọc khánh": "Ba Đình", "kim mã": "Ba Đình", "giảng võ": "Ba Đình",
    "đội cấn": "Ba Đình", "cống vị": "Ba Đình", "thành công": "Ba Đình",
    "láng hạ": "Đống Đa", "láng thượng": "Đống Đa", "ô chợ dừa": "Đống Đa", "trung liệt": "Đống Đa",
    "thịnh quang": "Đống Đa", "nam đồng": "Đống Đa", "quang trung": "Đống Đa",
    "vĩnh tuy": "Hai Bà Trưng", "thanh nhàn": "Hai Bà Trưng", "bạch mai": "Hai Bà Trưng", "lê đại hành": "Hai Bà Trưng",
    "phạm đình hổ": "Hai Bà Trưng", "trương định": "Hai Bà Trưng",
    "đại kim": "Hoàng Mai", "hoàng liệt": "Hoàng Mai", "linh đàm": "Hoàng Mai", "tân mai": "Hoàng Mai",
    "thịnh liệt": "Hoàng Mai", "hoàng văn thụ": "Hoàng Mai", "yên sở": "Hoàng Mai", "tương mai": "Hoàng Mai",
    "bồ đề": "Long Biên", "ngọc thụy": "Long Biên", "việt hưng": "Long Biên", "phúc đồng": "Long Biên",
    "sài đồng": "Long Biên", "thạch bàn": "Long Biên", "gia thụy": "Long Biên",
    "quảng an": "Tây Hồ", "xuân la": "Tây Hồ", "phú thượng": "Tây Hồ", "bưởi": "Tây Hồ", "thụy khuê": "Tây Hồ",
    "la khê": "Hà Đông", "văn quán": "Hà Đông", "mộ lao": "Hà Đông", "phúc la": "Hà Đông",
    "kiến hưng": "Hà Đông", "dương nội": "Hà Đông", "yết kiêu": "Hà Đông", "hà cầu": "Hà Đông",
    "dương xá": "Gia Lâm", "đa tốn": "Gia Lâm", "trâu quỳ": "Gia Lâm", "kiêu kỵ": "Gia Lâm", "đặng xá": "Gia Lâm",
    "an khánh": "Hoài Đức", "vân canh": "Hoài Đức", "kim chung": "Hoài Đức", "trạm trôi": "Hoài Đức",
    "tả thanh oai": "Thanh Trì", "tứ hiệp": "Thanh Trì", "ngũ hiệp": "Thanh Trì", "văn điển": "Thanh Trì",
}

# Các cụm giá có thể vô tình có trong tin rao -> tách bỏ hoàn toàn trước khi định giá.
_PRICE_CLAUSE_RE = re.compile(
    r"(?:giá(?:\s*(?:bán|chào|rao|chỉ|từ|khoảng|nhỉnh|chuẩn))?\s*[:\-]?\s*)?"
    r"\d+(?:[.,]\d+)?\s*(?:tỷ|tỉ|ty|triệu|tr|nghìn|ngàn|vnđ|vnd)\b"
    r"(?:\s*/\s*m\s*[2²])?",
    re.IGNORECASE,
)
_PRICE_GENERIC_RE = re.compile(
    r"\bgiá\s*(?:bán|chào|rao|thỏa thuận|thương lượng)\s*[:\-]?\s*(?:thỏa thuận|thương lượng|\d+(?:[.,]\d+)?\s*(?:t|tr|tỷ|tỉ)?)",
    re.IGNORECASE,
)

# Regex trích xuất diện tích, phòng ngủ, phòng tắm.
_AREA_UNIT_RE = re.compile(
    r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(?:m\s*[2²]|m2|mét\s*vuông|m(?=\s*(?:[,.\-–;)\n]|$|\s+\d+\s*(?:pn|ngủ|n\d+w|wc|vs))))",
    re.IGNORECASE,
)
_AREA_PREFIX_RE = re.compile(
    r"(?:diện\s*tích|dt|area)\s*[:\-=]?\s*(\d+(?:[.,]\d+)?)\b",
    re.IGNORECASE,
)
_NW_COMPACT_RE = re.compile(r"\b(\d+)\s*[nN]\s*(\d+)\s*[wW]\b")
_BED_RE = re.compile(
    r"\b(\d+)\s*(?:pn|p\.?\s*ngủ|phòng\s*ngủ|ngủ|ng\b|br|bed(?:room)?s?)",
    re.IGNORECASE,
)
_BATH_RE = re.compile(
    r"\b(\d+)\s*(?:wc|vs|vệ\s*sinh|nhà\s*vệ\s*sinh|p\.?\s*vệ\s*sinh|phòng\s*tắm|tắm|toilet)",
    re.IGNORECASE,
)

# Địa chỉ tường minh trong tin rao (theo tiền tố Đường/Phố/Dự án/Tòa/KĐT hoặc cụm sau "tại / ở / khu vực").
_ADDR_MARKER_RE = re.compile(
    r"\b(?:địa\s*chỉ|vị\s*trí|khu\s*vực|dự\s*án|tại|ở)\s*[:\-]?\s*([^\n.;!?]{4,120})",
    re.IGNORECASE,
)
_SPEC_NOISE_RE = re.compile(
    r"\b(?:chính\s*chủ|cần\s*bán|rao\s*bán|bán\s*gấp|bán\s*nhanh|bán|căn\s*hộ|chung\s*cư|"
    r"tập\s*thể|siêu\s*phẩm|căn\s*góc|lô\s*góc|tầng\s*(?:đẹp|cao|trung|thấp|\d+)|"
    r"diện\s*tích|dt|thiết\s*kế|sổ\s*(?:đỏ|hồng)(?:\s*(?:chính\s*chủ|lâu\s*dài|sang\s*tên(?:\s*ngay)?))?|"
    r"sđcc|chưa\s*(?:có\s*)?sổ|hợp\s*đồng\s*mua\s*bán|hđmb|"
    r"(?:đầy\s*đủ|full)\s*(?:nội\s*thất(?:\s*cao\s*cấp)?|đồ)|nội\s*thất\s*(?:cao\s*cấp|cơ\s*bản|đầy\s*đủ|đẹp)|"
    r"bàn\s*giao\s*thô|nhà\s*thô|đủ\s*đồ|ở\s*ngay|hà\s*nội|việt\s*nam)\b|"
    r"\b\d+(?:[.,]\d+)?\s*(?:m\s*[2²]|m2|mét\s*vuông|m(?=\s*(?:[,.\-–;)\n]|$|\s+\d)))\b|"
    r"\b\d+\s*[nN]\s*\d+\s*[wW]\b|"
    r"\b\d+\s*(?:pn(?:\s*\+\s*\d+)?|p\.?\s*ngủ|phòng\s*ngủ|ngủ|wc|vs|vệ\s*sinh|phòng\s*tắm|tắm)\b",
    re.IGNORECASE,
)
_WARD_INLINE_RE = re.compile(
    r"\b(?:phường|p\.|xã|x\.|thị\s*trấn|tt\.)\s*([a-zA-ZÀ-ỹ0-9\s\-]{2,35}?)(?=,|\.|;|\n|\bquận\b|\bhuyện\b|\bthị xã\b|\bhà nội\b|$)",
    re.IGNORECASE,
)


def _to_float(raw: str) -> float | None:
    try:
        return float(raw.replace(",", "."))
    except ValueError:
        return None


def strip_price_mentions(raw_text: str) -> tuple[str, list[str]]:
    """Loại bỏ mọi thông tin giá khỏi văn bản bài đăng để đảm bảo định giá độc lập."""
    removed: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        removed.append(match.group(0).strip())
        return " "

    cleaned = _PRICE_CLAUSE_RE.sub(_collect, raw_text)
    cleaned = _PRICE_GENERIC_RE.sub(_collect, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, removed


def extract_legal_flag(raw_text: str) -> int | None:
    low = normalize_text(raw_text).casefold()
    asc = strip_accents(low)
    if (
        re.search(r"\b(?:chưa|không)\s+(?:có\s+)?sổ\b|\bhợp\s*đồng\s*mua\s*bán\b|\bhđmb\b", low)
        or re.search(r"\b(?:chua|khong)\s+(?:co\s+)?so\b|\bhop\s*dong\s*mua\s*ban\b|\bhdmb\b", asc)
    ):
        return 0
    if re.search(r"\b(?:đang\s*chờ|sắp|chờ|đợi)\b.{0,25}\bsổ\b", low) or re.search(r"\b(?:dang\s*cho|sap|cho|doi)\b.{0,25}\bso\b", asc):
        return None
    if re.search(r"\bsổ\s*(?:đỏ|hồng)\b|\bsđcc\b|\bsổ\s*lâu\s*dài\b", low) or re.search(r"\bso\s*(?:do|hong)\b|\bsdcc\b|\bso\s*lau\s*dai\b", asc):
        return 1
    return None


def extract_interior_level(raw_text: str) -> int | None:
    low = normalize_text(raw_text).casefold()
    asc = strip_accents(low)
    if (
        re.search(r"\b(?:không|chưa)\s+(?:có\s+)?nội\s*thất\b|\bbàn\s*giao\s*thô\b|\bnhà\s*thô\b", low)
        or re.search(r"\b(?:khong|chua)\s+(?:co\s+)?noi\s*that\b|\bban\s*giao\s*tho\b|\bnha\s*tho\b", asc)
    ):
        return 0
    if (
        re.search(
            r"\b(?:đầy\s*đủ\s*nội\s*thất|full\s*nội\s*thất|nội\s*thất\s*đầy\s*đủ|"
            r"nội\s*thất\s*cao\s*cấp|full\s*đồ|đủ\s*đồ|full\s*nt|xách\s*vali\s*vào\s*ở)\b",
            low,
        )
        or re.search(
            r"\b(?:day\s*du\s*noi\s*that|full\s*noi\s*that|noi\s*that\s*day\s*du|"
            r"noi\s*that\s*cao\s*cap|full\s*do|du\s*do|xach\s*vali\s*vao\s*o)\b",
            asc,
        )
    ):
        return 2
    if re.search(r"\b(?:nội\s*thất\s*cơ\s*bản|đồ\s*cơ\s*bản|cơ\s*bản|ntcb)\b", low) or re.search(
        r"\b(?:noi\s*that\s*co\s*ban|do\s*co\s*ban|co\s*ban)\b", asc
    ):
        return 1
    return None


def extract_district(raw_text: str) -> str | None:
    low = normalize_text(raw_text).casefold()
    ascii_low = strip_accents(low)
    for name, pat_uni, pat_asc in _DISTRICT_PATTERNS:
        if pat_uni.search(low) or pat_asc.search(ascii_low):
            return name
    # Suy luận theo tên phường/xã quen thuộc nếu không viết rõ quận.
    for ward_key, dist in _WARD_TO_DISTRICT_SEED.items():
        if re.search(rf"(?<![\w]){re.escape(ward_key)}(?![\w])", low):
            return dist
    return None


def extract_ward_info(raw_text: str) -> tuple[str | None, str | None, str]:
    """Trích ward_raw và ánh xạ sang đơn vị hành chính cấp xã 2025."""
    ward_raw = extract_ward(raw_text)
    if not ward_raw:
        m = _WARD_INLINE_RE.search(raw_text)
        if m:
            ward_raw = m.group(1).strip(" ,.-")
    if not ward_raw:
        low = normalize_text(raw_text).casefold()
        district_norms = {norm_ward(d) for d in DISTRICT_COORDS}
        for old_candidates in NEW_TO_OLD.values():
            for old_name in old_candidates:
                n = norm_ward(old_name)
                if len(n) >= 5 and n not in district_norms:
                    m_old = re.search(rf"(?<![\w]){re.escape(n)}(?![\w])", low)
                    if m_old:
                        prefix_slice = low[max(0, m_old.start() - 18) : m_old.start()]
                        if re.search(r"(?:đường|phố|ngõ|số|\d)\s*$", prefix_slice):
                            continue
                        ward_raw = old_name
                        break
            if ward_raw:
                break
    if not ward_raw:
        return None, None, "no_ward"
    ward_2025, method = map_old_to_new(ward_raw)
    return ward_raw, ward_2025, method


def _clean_address_phrase(raw: str) -> str:
    cleaned = _SPEC_NOISE_RE.sub(" ", raw)
    cleaned = re.sub(r"\s*,\s*(?:,\s*)+", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-;:")
    return cleaned


def parse_listing_text(
    listing_text: str,
    explicit_address: str | None = None,
    explicit_district: str | None = None,
) -> dict[str, Any]:
    """Phân tích tin rao bán chung cư (không dùng giá) thành bộ đặc trưng có cấu trúc."""
    raw = normalize_text(listing_text)
    clean_text, stripped_prices = strip_price_mentions(raw)

    # 1. Diện tích (m²)
    area_m2: float | None = None
    for pat in (_AREA_UNIT_RE, _AREA_PREFIX_RE):
        for m in pat.finditer(clean_text):
            val = _to_float(m.group(1))
            if val is not None and 15.0 <= val <= 500.0:
                area_m2 = round(val, 2)
                break
        if area_m2 is not None:
            break

    # 2. Phòng ngủ & phòng tắm
    bedrooms: int | None = None
    bathrooms: int | None = None
    m_nw = _NW_COMPACT_RE.search(clean_text)
    if m_nw:
        b1, b2 = int(m_nw.group(1)), int(m_nw.group(2))
        if 0 <= b1 <= 15 and 0 <= b2 <= 10:
            bedrooms, bathrooms = b1, b2
    if bedrooms is None:
        m_bed = _BED_RE.search(clean_text)
        if m_bed:
            b = int(m_bed.group(1))
            if 0 <= b <= 15:
                bedrooms = b
        elif re.search(r"\bstudio\b", clean_text, re.IGNORECASE):
            bedrooms = 1
    if bathrooms is None:
        m_bath = _BATH_RE.search(clean_text)
        if m_bath:
            w = int(m_bath.group(1))
            if 0 <= w <= 10:
                bathrooms = w

    # 3. Pháp lý & nội thất
    has_red_book = extract_legal_flag(clean_text)
    interior_level = extract_interior_level(clean_text)

    # 4. Vị trí địa lý (Quận/Huyện, Phường/Xã, chuỗi địa chỉ / dự án)
    combined_loc = normalize_text(
        ", ".join(p for p in (explicit_address or "", explicit_district or "", clean_text) if p)
    )
    district = (
        normalize_text(explicit_district)
        if explicit_district and normalize_text(explicit_district) in DISTRICT_COORDS
        else extract_district(combined_loc)
    )
    ward_raw, ward_2025, ward_method = extract_ward_info(combined_loc)

    address_query = normalize_text(explicit_address)
    if not address_query:
        m_addr = _ADDR_MARKER_RE.search(clean_text)
        raw_addr = normalize_text(m_addr.group(1)) if m_addr else clean_text
        address_query = _clean_address_phrase(raw_addr) or raw_addr

    return {
        "clean_text": clean_text,
        "stripped_price_mentions": stripped_prices,
        "area_m2": area_m2,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "has_red_book": has_red_book,
        "interior_level": interior_level,
        "district": district,
        "ward_raw": ward_raw,
        "ward_2025": ward_2025,
        "ward_2025_method": ward_method,
        "address_query": address_query,
    }
