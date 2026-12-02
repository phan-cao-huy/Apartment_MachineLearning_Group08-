# -*- coding: utf-8 -*-
"""Trích xuất đặc trưng căn hộ & địa điểm từ nhiều định dạng tin rao (bài viết, bảng thông số, tin viết tắt)."""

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
    return re.sub(r"[ \t\r\f\v]+", " ", s)


def _collapse_spaces(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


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

# Viết tắt quận/huyện phổ biến trong tin rao thực tế
_DISTRICT_ABBREVS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:q\.?\s*)?hbt\b", re.IGNORECASE), "Hai Bà Trưng"),
    (re.compile(r"\b(?:q\.?\s*)?ntl\b", re.IGNORECASE), "Nam Từ Liêm"),
    (re.compile(r"\b(?:q\.?\s*)?btl\b", re.IGNORECASE), "Bắc Từ Liêm"),
    (re.compile(r"\bq\.?\s*cg\b|,\s*cg(?:\s*,|\s*hn\b|$)", re.IGNORECASE), "Cầu Giấy"),
    (re.compile(r"\bq\.?\s*hđ\b|,\s*hđ(?:\s*,|\s*hn\b|$)", re.IGNORECASE), "Hà Đông"),
    (re.compile(r"\bq\.?\s*đđ\b|,\s*đđ(?:\s*,|\s*hn\b|$)", re.IGNORECASE), "Đống Đa"),
    (re.compile(r"\bq\.?\s*hk\b|,\s*hk(?:\s*,|\s*hn\b|$)", re.IGNORECASE), "Hoàn Kiếm"),
    (re.compile(r"\bq\.?\s*bđ\b|,\s*bđ(?:\s*,|\s*hn\b|$)", re.IGNORECASE), "Ba Đình"),
    (re.compile(r"\bq\.?\s*hm\b|,\s*hm(?:\s*,|\s*hn\b|$)", re.IGNORECASE), "Hoàng Mai"),
    (re.compile(r"\bq\.?\s*lb\b|,\s*lb(?:\s*,|\s*hn\b|$)", re.IGNORECASE), "Long Biên"),
    (re.compile(r"\bq\.?\s*tx\b|,\s*tx(?:\s*,|\s*hn\b|$)", re.IGNORECASE), "Thanh Xuân"),
    (re.compile(r"\bh\.?\s*gl\b|,\s*gl(?:\s*,|\s*hn\b|$)", re.IGNORECASE), "Gia Lâm"),
]

# Bảng ánh xạ phường/xã & cụm dự án quen thuộc -> Quận/Huyện cũ
_WARD_TO_DISTRICT_SEED: dict[str, str] = {
    "mễ trì": "Nam Từ Liêm", "mỹ đình 1": "Nam Từ Liêm", "mỹ đình 2": "Nam Từ Liêm", "mỹ đình": "Nam Từ Liêm",
    "tây mỗ": "Nam Từ Liêm", "đại mỗ": "Nam Từ Liêm", "trung văn": "Nam Từ Liêm", "phú đô": "Nam Từ Liêm",
    "cầu diễn": "Nam Từ Liêm", "phương canh": "Nam Từ Liêm", "xuân phương": "Nam Từ Liêm",
    "phú diễn": "Bắc Từ Liêm", "cổ nhuế 1": "Bắc Từ Liêm", "cổ nhuế 2": "Bắc Từ Liêm", "cổ nhuế": "Bắc Từ Liêm",
    "xuân đỉnh": "Bắc Từ Liêm", "xuân tảo": "Bắc Từ Liêm",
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
    "tân triều": "Thanh Trì", "đông hội": "Đông Anh",
}

# Dự án / địa danh nổi tiếng giúp suy luận nhanh quận khi bài đăng không ghi quận
_PROJECT_DISTRICT_HINTS: list[tuple[str, str]] = [
    ("vin cổ loa", "Đông Anh"), ("vinhomes cổ loa", "Đông Anh"), ("global gate", "Đông Anh"),
    ("smart city", "Nam Từ Liêm"), ("masteri west heights", "Nam Từ Liêm"), ("the matrix one", "Nam Từ Liêm"),
    ("vinhomes skylake", "Nam Từ Liêm"), ("roman plaza", "Nam Từ Liêm"), ("the zei", "Nam Từ Liêm"),
    ("ocean park", "Gia Lâm"), ("the zurich", "Gia Lâm"), ("the pavilion", "Gia Lâm"),
    ("times city", "Hai Bà Trưng"), ("park hill", "Hai Bà Trưng"), ("hinode city", "Hai Bà Trưng"),
    ("imperia sky garden", "Hai Bà Trưng"),
    ("royal city", "Thanh Xuân"), ("rivera park", "Thanh Xuân"), ("imperia garden", "Thanh Xuân"),
    ("goldseason", "Thanh Xuân"), ("hapulico", "Thanh Xuân"), ("fivestar garden", "Thanh Xuân"),
    ("vinhomes metropolis", "Ba Đình"), ("liễu giai", "Ba Đình"),
    ("d'capitale", "Cầu Giấy"), ("d capitall", "Cầu Giấy"), ("thăng long number one", "Cầu Giấy"),
    ("nam trung yên", "Cầu Giấy"), ("trung yên", "Cầu Giấy"), ("hà nội paragon", "Cầu Giấy"),
    ("discovery complex", "Cầu Giấy"), ("mipec rubik", "Cầu Giấy"),
    ("goldmark city", "Bắc Từ Liêm"), ("ngoại giao đoàn", "Bắc Từ Liêm"), ("an bình city", "Bắc Từ Liêm"),
    ("ciputra", "Tây Hồ"), ("kosmo tây hồ", "Tây Hồ"), ("sunshine riverside", "Tây Hồ"), ("starlake", "Tây Hồ"),
    ("eco green", "Thanh Trì"), ("thanh hà", "Hà Đông"), ("xa la", "Hà Đông"), ("văn khê", "Hà Đông"),
    ("nam đô complex", "Hoàng Mai"), ("feliz home", "Hoàng Mai"), ("gamuda", "Hoàng Mai"),
    ("tân tây đô", "Đan Phượng"),
]

# Các cụm giá có thể có trong bài đăng -> tách bỏ hoàn toàn trước khi định giá.
_PRICE_CLAUSE_RE = re.compile(
    r"(?:giá(?:\s*(?:bán|chào|rao|chỉ|từ|khoảng|nhỉnh|chuẩn|rẻ|thật|cực\s*chất))?\s*[:\-]?\s*)?"
    r"\d+(?:[.,]\d+)?\s*(?:tỷ|tỉ|ty|triệu|tr|nghìn|ngàn|vnđ|vnd)\b"
    r"(?:\s*\d{2,3}\b|\s*/\s*m\s*[2²])?",
    re.IGNORECASE,
)
_PRICE_GENERIC_RE = re.compile(
    r"\bgiá\s*(?:bán|chào|rao|thỏa thuận|thương lượng|tốt|rẻ|mềm)?\s*[:\-]?\s*"
    r"(?:thỏa\s*thuận|thương\s*lượng|nhỉnh\s*\d+(?:[.,]\d+)?\s*(?:t|tr|tỷ|tỉ)?|\d+(?:[.,]\d+)?\s*(?:t|tr|tỷ|tỉ))",
    re.IGNORECASE,
)
_PHONE_HASHTAG_RE = re.compile(
    r"\[phone_number\]|#[a-zA-ZÀ-ỹ0-9_]+|(?<!\d)0\d{2,3}[.\s,-]?\d{3}[.\s,-]?\d{3,4}(?!\d)",
    re.IGNORECASE,
)

# Regex đa dạng trích xuất diện tích, phòng ngủ, phòng tắm (hỗ trợ cả Key: Value và viết tắt).
_AREA_KV_RE = re.compile(
    r"(?:^|\n)\s*[-•*✅👉]?\s*(?:diện\s*tích(?:\s*(?:thông\s*thủy|tim\s*tường|sử\s*dụng|căn\s*hộ))?|dt|area)"
    r"\s*[:\-=]\s*(\d+(?:[.,]\d+)?)\s*(?:m\s*[2²]|m2|mét\s*vuông|m\b)?",
    re.IGNORECASE,
)
_AREA_UNIT_EXPLICIT_RE = re.compile(
    r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(?:m\s*[2²]|m2|mét\s*vuông|m\s*vuông)\b",
    re.IGNORECASE,
)
_AREA_M_BARE_RE = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*m\b(?![\w.])", re.IGNORECASE)
_AREA_INLINE_PREFIX_RE = re.compile(
    r"\b(?:diện\s*tích|dt|area)\s*[:\-=]?\s*(\d+(?:[.,]\d+)?)\b",
    re.IGNORECASE,
)
_NON_AREA_M_PREFIX_RE = re.compile(
    r"(?:cách|bán\s*kính|tới|ra|ngõ|đường|hẻm|mặt\s*tiền|rộng|cao|sâu|ban\s*công|hành\s*lang)\s*$",
    re.IGNORECASE,
)

_NW_COMPACT_RE = re.compile(r"\b(\d+)\s*[nN]\s*[-–/,+]?\s*(\d+)\s*(?:wc|vs|w)\b", re.IGNORECASE)
_BED_KV_RE = re.compile(
    r"(?:^|\n)\s*[-•*✅👉]?\s*(?:số\s*)?(?:phòng\s*ngủ|pn|ngủ|bedrooms?)\s*[:\-=]\s*(\d+)\b",
    re.IGNORECASE,
)
_BATH_KV_RE = re.compile(
    r"(?:^|\n)\s*[-•*✅👉]?\s*(?:số\s*)?(?:phòng\s*tắm|phòng\s*vệ\s*sinh|nhà\s*vệ\s*sinh|vệ\s*sinh|toilet|wc|vs|bathrooms?)\s*[:\-=]\s*(\d+)\b",
    re.IGNORECASE,
)
_BED_RE = re.compile(
    r"(?:\b|(?<=\d)|(?<=[\-–/,+]))(\d+)\s*(?:pn(?:\s*\+\s*\d*)?|p\.?\s*ngủ|phòng\s*ngủ|ngủ|ng\b|br\b|bed(?:room)?s?\b)",
    re.IGNORECASE,
)
_BATH_RE = re.compile(
    r"(?:\b|(?<=pn)|(?<=n)|(?<=[\s,/\-–+]))(\d+)\s*(?:wc|vs|vệ\s*sinh|nhà\s*vệ\s*sinh|p\.?\s*vệ\s*sinh|phòng\s*tắm|tắm|toilet)\b",
    re.IGNORECASE,
)

# Địa chỉ trên dòng riêng hoặc sau các từ khóa địa chỉ
_ADDR_KV_LINE_RE = re.compile(
    r"(?:^|\n)\s*[-•*✅👉📍]?\s*(?:địa\s*chỉ|vị\s*trí|khu\s*vực|dự\s*án|tòa\s*nhà|tọa\s*lạc(?:\s*tại)?)\s*[:\-]\s*([^\n]+)",
    re.IGNORECASE,
)
_ADDR_MARKER_RE = re.compile(
    r"\b(?:địa\s*chỉ|vị\s*trí|khu\s*vực|dự\s*án|tọa\s*lạc\s*tại|tại|ở|tòa)\s*[:\-]?\s*([^\n.;!?]{4,130})",
    re.IGNORECASE,
)
_WARD_INLINE_RE = re.compile(
    r"\b(?:phường|p\.|xã|x\.|thị\s*trấn|tt\.)\s*([a-zA-ZÀ-ỹ0-9\s\-]{2,35}?)(?=,|\.|;|\n|\bquận\b|\bhuyện\b|\bthị xã\b|\bhà nội\b|$)",
    re.IGNORECASE,
)
_SPEC_NOISE_RE = re.compile(
    r"\b(?:chính\s*chủ|cần\s*bán|rao\s*bán|gửi\s*bán|bán\s*gấp|bán\s*nhanh|bán\s*lại|bán|căn\s*hộ|chung\s*cư|"
    r"chinh\s*chu|can\s*ban|rao\s*ban|ban\s*gap|ban\s*nhanh|ban|can\s*ho|chung\s*cu|"
    r"tập\s*thể|siêu\s*phẩm|hàng\s*hiếm|duy\s*nhất|căn\s*góc|lô\s*góc|thoáng\s*sáng|nhà\s*đẹp|hướng\s*mát|"
    r"tầng\s*(?:đẹp|cao|trung|thấp|\d+)|ban\s*công\s*(?:đông\s*nam|tây\s*nam|đông\s*bắc|tây\s*bắc|nam|bắc|đông|tây)?|"
    r"view\s*(?:hồ|thành\s*phố|thoáng|đẹp|sông)?|diện\s*tích(?:\s*(?:thông\s*thủy|tim\s*tường))?|dt|thiết\s*kế|"
    r"phòng\s*ngủ|phòng\s*tắm|phòng\s*vệ\s*sinh|vệ\s*sinh|toilet|pháp\s*lý|nội\s*thất|noi\s*that|"
    r"sổ\s*(?:đỏ|hồng)(?:\s*(?:chính\s*chủ|lâu\s*dài|sẵn|sang\s*tên(?:\s*ngay)?))?|"
    r"so\s*(?:do|hong)|sđcc|sdcc|shcc|chưa\s*(?:có\s*)?sổ|đã\s*có\s*sổ|hợp\s*đồng\s*mua\s*bán|hđmb|hdmb|"
    r"(?:đầy\s*đủ|full)\s*(?:nội\s*thất(?:\s*cao\s*cấp)?|noi\s*that|đồ|nt)?|nội\s*thất\s*(?:cao\s*cấp|cơ\s*bản|đầy\s*đủ|đẹp|gắn\s*tường|liền\s*tường)|"
    r"bàn\s*giao\s*(?:thô|cơ\s*bản)|nhà\s*thô|đủ\s*đồ|ở\s*ngay|xem\s*nhà|liên\s*hệ|lh|hotline|hà\s*nội|việt\s*nam|hn)\b|"
    r"\b(?:cc|ch|chcc|bc|lô|tòa|toà)\b(?=\s|$|,)|"
    r"\b\d+(?:[.,]\d+)?\s*(?:m\s*[2²]|m2|mét\s*vuông|m(?=\s|$|[,.\-–;)\n]))\b|"
    r"\b\d+\s*[nN]\s*[-–/,+]?\s*\d*\s*(?:wc|vs|w)?\b|"
    r"(?:\b|(?<=pn)|(?<=n))\d+\s*(?:pn(?:\s*\+\s*\d*)?|p\.?\s*ngủ|ngủ|wc|vs|phòng)(?:\s*\d+\s*(?:wc|vs|w))?\b",
    re.IGNORECASE,
)


def _to_float(raw: str) -> float | None:
    try:
        return float(raw.replace(",", "."))
    except ValueError:
        return None


def strip_price_mentions(raw_text: str) -> tuple[str, list[str]]:
    """Loại bỏ số điện thoại, hashtag và mọi thông tin giá khỏi bài đăng."""
    text_no_phone = _PHONE_HASHTAG_RE.sub(" ", raw_text)
    removed: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        val = match.group(0).strip()
        if val:
            removed.append(val)
        return " "

    cleaned = _PRICE_CLAUSE_RE.sub(_collect, text_no_phone)
    cleaned = _PRICE_GENERIC_RE.sub(_collect, cleaned)
    # Giữ nguyên xuống dòng (\n) để phân tích định dạng Key: Value theo dòng
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    cleaned = re.sub(r"\n\s+", "\n", cleaned).strip()
    return cleaned, removed


def extract_legal_flag(raw_text: str) -> int | None:
    low = normalize_text(raw_text).casefold()
    asc = strip_accents(low)
    if (
        re.search(r"\b(?:chưa|không)\s+(?:có\s+)?sổ\b|\bhợp\s*đồng\s*mua\s*bán\b|\bhđmb\b|\bvi\s*bằng\b", low)
        or re.search(r"\b(?:chua|khong)\s+(?:co\s+)?so\b|\bhop\s*dong\s*mua\s*ban\b|\bhdmb\b|\bvi\s*bang\b", asc)
    ):
        return 0
    if re.search(r"\b(?:đang\s*chờ|sắp|chờ|đợi)\b.{0,25}\bsổ\b", low) or re.search(r"\b(?:dang\s*cho|sap|cho|doi)\b.{0,25}\bso\b", asc):
        return None
    if (
        re.search(r"\bsổ\s*(?:đỏ|hồng|sẵn|lâu\s*dài)\b|\b(?:đã|sẵn)\s*có\s*sổ\b|\bpháp\s*lý\s*[:\-]\s*(?:đã\s*có\s*)?sổ\b|\bsđcc\b|\bshcc\b", low)
        or re.search(r"\bso\s*(?:do|hong|san|lau\s*dai)\b|\b(?:da|san)\s*co\s*so\b|\bphap\s*ly\s*[:\-]\s*(?:da\s*co\s*)?so\b|\bsdcc\b|\bshcc\b", asc)
    ):
        return 1
    return None


def extract_interior_level(raw_text: str) -> int | None:
    low = normalize_text(raw_text).casefold()
    asc = strip_accents(low)
    if (
        re.search(r"\b(?:không|chưa)\s+(?:có\s+)?nội\s*thất\b|\bbàn\s*giao\s*thô\b|\bnhà\s*thô\b|\bnội\s*thất\s*[:\-]\s*(?:không|trống|thô)\b", low)
        or re.search(r"\b(?:khong|chua)\s+(?:co\s+)?noi\s*that\b|\bban\s*giao\s*tho\b|\bnha\s*tho\b|\bnoi\s*that\s*[:\-]\s*(?:khong|trong|tho)\b", asc)
    ):
        return 0
    if (
        re.search(
            r"\b(?:đầy\s*đủ\s*nội\s*thất|full\s*nội\s*thất|nội\s*thất\s*đầy\s*đủ|"
            r"nội\s*thất\s*cao\s*cấp|nt\s*cao\s*cấp|full\s*đồ|đủ\s*đồ|full\s*nt|xách\s*vali\s*vào\s*ở|"
            r"nội\s*thất\s*[:\-]\s*(?:đầy\s*đủ|full|cao\s*cấp))\b",
            low,
        )
        or re.search(
            r"\b(?:day\s*du\s*noi\s*that|full\s*noi\s*that|noi\s*that\s*day\s*du|"
            r"noi\s*that\s*cao\s*cap|nt\s*cao\s*cap|full\s*do|du\s*do|full\s*nt|xach\s*vali\s*vao\s*o|"
            r"noi\s*that\s*[:\-]\s*(?:day\s*du|full|cao\s*cap))\b",
            asc,
        )
    ):
        return 2
    if (
        re.search(r"\b(?:nội\s*thất\s*(?:cơ\s*bản|gắn\s*tường|liền\s*tường)|đồ\s*cơ\s*bản|nt\s*cơ\s*bản|cơ\s*bản|ntcb|nội\s*thất\s*[:\-]\s*cơ\s*bản)\b", low)
        or re.search(r"\b(?:noi\s*that\s*(?:co\s*ban|gan\s*tuong|lien\s*tuong)|do\s*co\s*ban|nt\s*co\s*ban|co\s*ban|ntcb|noi\s*that\s*[:\-]\s*co\s*ban)\b", asc)
    ):
        return 1
    return None


def extract_district(raw_text: str) -> str | None:
    low = _collapse_spaces(normalize_text(raw_text)).casefold()
    ascii_low = strip_accents(low)
    for name, pat_uni, pat_asc in _DISTRICT_PATTERNS:
        if pat_uni.search(low) or pat_asc.search(ascii_low):
            return name
    for abbrev_pat, dist_name in _DISTRICT_ABBREVS:
        if abbrev_pat.search(low):
            return dist_name
    for ward_key, dist in _WARD_TO_DISTRICT_SEED.items():
        w_asc = strip_accents(ward_key)
        if re.search(rf"(?<![\w]){re.escape(ward_key)}(?![\w])", low) or re.search(
            rf"(?<![a-z0-9]){re.escape(w_asc)}(?![a-z0-9])", ascii_low
        ):
            return dist
    for proj_key, dist in _PROJECT_DISTRICT_HINTS:
        p_asc = strip_accents(proj_key)
        if proj_key in low or p_asc in ascii_low:
            return dist
    return None


def extract_ward_info(raw_text: str) -> tuple[str | None, str | None, str]:
    """Trích ward_raw và ánh xạ sang đơn vị hành chính cấp xã 2025."""
    flat = _collapse_spaces(raw_text)
    ward_raw = extract_ward(flat)
    if not ward_raw:
        m = _WARD_INLINE_RE.search(flat)
        if m:
            ward_raw = m.group(1).strip(" ,.-")
    if not ward_raw:
        low = normalize_text(flat).casefold()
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
    cleaned = raw
    # Mở rộng viết tắt phổ biến trước khi lọc noise
    cleaned = re.sub(r"\b(?:q\.?\s*)?hbt\b", "Hai Bà Trưng", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:q\.?\s*)?ntl\b", "Nam Từ Liêm", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:q\.?\s*)?btl\b", "Bắc Từ Liêm", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bvin\s+(?=[a-zA-ZÀ-ỹ])", "Vinhomes ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:kđtm|đtm)\b", "Khu đô thị mới", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:kđt|kdt)\b", "Khu đô thị", cleaned, flags=re.IGNORECASE)
    cleaned = _SPEC_NOISE_RE.sub(" ", cleaned)
    # Loại emoji / ký tự trang trí nhưng giữ dấu chữ tiếng Việt, số, dấu phẩy, gạch nối, chấm
    cleaned = re.sub(r"[^\w\s,.\-/]", " ", cleaned)
    cleaned = re.sub(r"\s*,\s*(?:,\s*)+", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-;:/")
    return cleaned


def parse_listing_text(
    listing_text: str,
    explicit_address: str | None = None,
    explicit_district: str | None = None,
) -> dict[str, Any]:
    """Phân tích tin rao bán chung cư nhiều định dạng (không dùng giá) thành bộ đặc trưng có cấu trúc."""
    raw = normalize_text(listing_text)
    clean_text, stripped_prices = strip_price_mentions(raw)
    flat_text = _collapse_spaces(clean_text)

    # 1. Diện tích (m²): ưu tiên dòng Key: Value -> đơn vị m2/m² rõ ràng -> m đơn -> DT inline
    area_m2: float | None = None
    for pat in (_AREA_KV_RE, _AREA_UNIT_EXPLICIT_RE, _AREA_INLINE_PREFIX_RE):
        for m in pat.finditer(clean_text):
            val = _to_float(m.group(1))
            if val is not None and 15.0 <= val <= 500.0:
                area_m2 = round(val, 2)
                break
        if area_m2 is not None:
            break
    if area_m2 is None:
        for m in _AREA_M_BARE_RE.finditer(clean_text):
            prefix = clean_text[max(0, m.start() - 20) : m.start()]
            if _NON_AREA_M_PREFIX_RE.search(prefix):
                continue
            val = _to_float(m.group(1))
            if val is not None and 15.0 <= val <= 500.0:
                area_m2 = round(val, 2)
                break

    # 2. Phòng ngủ & phòng tắm
    bedrooms: int | None = None
    bathrooms: int | None = None
    m_nw = _NW_COMPACT_RE.search(flat_text)
    if m_nw:
        b1, b2 = int(m_nw.group(1)), int(m_nw.group(2))
        if 0 <= b1 <= 15 and 0 <= b2 <= 10:
            bedrooms, bathrooms = b1, b2
    if bedrooms is None:
        for pat in (_BED_KV_RE, _BED_RE):
            m_bed = pat.search(clean_text)
            if m_bed:
                b = int(m_bed.group(1))
                if 0 <= b <= 15:
                    bedrooms = b
                    break
        if bedrooms is None and re.search(r"\bstudio\b", flat_text, re.IGNORECASE):
            bedrooms = 1
    if bathrooms is None:
        for pat in (_BATH_KV_RE, _BATH_RE):
            m_bath = pat.search(clean_text)
            if m_bath:
                w = int(m_bath.group(1))
                if 0 <= w <= 10:
                    bathrooms = w
                    break

    # 3. Pháp lý & nội thất
    has_red_book = extract_legal_flag(flat_text)
    interior_level = extract_interior_level(flat_text)

    # 4. Vị trí địa lý (Quận/Huyện, Phường/Xã, chuỗi địa chỉ / dự án)
    combined_loc = _collapse_spaces(
        ", ".join(p for p in (explicit_address or "", explicit_district or "", flat_text) if p)
    )
    district = (
        _collapse_spaces(normalize_text(explicit_district))
        if explicit_district and _collapse_spaces(normalize_text(explicit_district)) in DISTRICT_COORDS
        else extract_district(combined_loc)
    )
    ward_raw, ward_2025, ward_method = extract_ward_info(combined_loc)

    address_query = _collapse_spaces(normalize_text(explicit_address))
    if not address_query:
        m_kv_addr = _ADDR_KV_LINE_RE.search(clean_text)
        if m_kv_addr:
            address_query = _clean_address_phrase(m_kv_addr.group(1)) or m_kv_addr.group(1).strip()
        else:
            m_addr = _ADDR_MARKER_RE.search(flat_text)
            raw_addr = m_addr.group(1) if m_addr else flat_text
            cleaned_addr = _clean_address_phrase(raw_addr)
            # Nếu cụm sau marker quá ngắn sau khi lọc (vd "tại đây"), quay lại lọc trên toàn văn bản
            if len(cleaned_addr) < 4:
                cleaned_addr = _clean_address_phrase(flat_text)
            address_query = cleaned_addr or _collapse_spaces(raw_addr)

    return {
        "clean_text": flat_text,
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
