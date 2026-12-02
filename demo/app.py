# -*- coding: utf-8 -*-
"""Ứng dụng Demo Định giá Chung cư Hà Nội (FastAPI + OpenStreetMap + Ensemble/XGBoost/LightGBM)."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "core"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from d_enrich import DISTRICT_COORDS  # noqa: E402
from listing_parser import parse_listing_text  # noqa: E402
from valuation_models import ValuationService  # noqa: E402

SAMPLE_LISTINGS = [
    {
        "id": "metropolis",
        "label": "Ba Đình · Vinhomes Metropolis",
        "tag": "Cao cấp trung tâm",
        "listing_text": (
            "Chính chủ bán căn hộ chung cư Vinhomes Metropolis - Liễu Giai, Ba Đình, Hà Nội. "
            "Diện tích 80m2, thiết kế 2 phòng ngủ, 2 vệ sinh, sổ đỏ lâu dài, full nội thất cao cấp."
        ),
    },
    {
        "id": "rivera_park",
        "label": "Thanh Xuân · Rivera Park",
        "tag": "Nội đô tầm trung-cao",
        "listing_text": (
            "Bán căn hộ Rivera Park 69 Vũ Trọng Phụng, Thanh Xuân Trung, Thanh Xuân. "
            "Diện tích 92m2, 3 ngủ, 2 wc, full đồ, đã có sổ hồng chính chủ."
        ),
    },
    {
        "id": "times_city",
        "label": "Hai Bà Trưng · Times City",
        "tag": "KĐT lớn nội đô",
        "listing_text": (
            "Cần bán căn hộ chung cư Times City, Minh Khai, Hai Bà Trưng, Hà Nội. "
            "Diện tích 110 m2, 3PN, 2WC, nội thất đầy đủ, sổ đỏ sang tên ngay."
        ),
    },
    {
        "id": "sdu_hadong",
        "label": "Hà Đông · SDU 143 Trần Phú",
        "tag": "Gần ga Metro",
        "listing_text": (
            "Bán gấp căn hộ 69m 2 ngủ 2wc, sổ đỏ sang tên ngay tại Chung cư SDU 143 Trần Phú, "
            "Phường Văn Quán, Hà Đông, nội thất cơ bản."
        ),
    },
    {
        "id": "goldmark",
        "label": "Bắc Từ Liêm · Goldmark City",
        "tag": "Khu Tây Hà Nội",
        "listing_text": (
            "Bán căn hộ Goldmark City, 136 Hồ Tùng Mậu, Phú Diễn, Bắc Từ Liêm. "
            "DT 83.5m2, 2PN 2VS, full nội thất đẹp, sổ hồng chính chủ."
        ),
    },
]

_service: ValuationService | None = None


def get_service() -> ValuationService:
    global _service
    if _service is None:
        _service = ValuationService()
    return _service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_service()
    yield


app = FastAPI(
    title="Định giá Chung cư Hà Nội - Đề tài 5",
    description="Demo sản phẩm định giá chung cư theo vị trí địa lý và đặc trưng tin rao bán.",
    lifespan=lifespan,
)

STATIC_DIR = ROOT_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ParseRequest(BaseModel):
    listing_text: str = ""
    address: str | None = None
    district: str | None = None
    use_nominatim: bool = False


class GeocodeRequest(BaseModel):
    address: str = ""
    district: str | None = None
    ward: str | None = None
    lat: float | None = None
    lon: float | None = None
    use_nominatim: bool = False


class PredictRequest(BaseModel):
    listing_text: str = ""
    address: str | None = None
    district: str | None = None
    ward: str | None = None
    area_m2: float | None = Field(default=None, ge=15.0, le=500.0)
    bedrooms: int | None = Field(default=None, ge=0, le=15)
    bathrooms: int | None = Field(default=None, ge=0, le=10)
    has_red_book: int | None = Field(default=None, ge=0, le=1)
    interior_level: int | None = Field(default=None, ge=0, le=2)
    lat: float | None = None
    lon: float | None = None
    use_nominatim: bool = False
    model: str = "ensemble"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    svc = get_service()
    return {
        "metadata": svc.metadata,
        "model_order": svc.model_order,
        "districts": sorted(DISTRICT_COORDS.keys()),
        "district_coords": {k: list(v) for k, v in DISTRICT_COORDS.items()},
        "poi_counts": svc.geo.poi_counts,
        "sample_listings": SAMPLE_LISTINGS,
    }


@app.get("/api/suggest_locations")
def suggest_locations(
    q: str = Query(default=""),
    district: str | None = Query(default=None),
    limit: int = Query(default=10, ge=1, le=30),
) -> dict[str, Any]:
    svc = get_service()
    return {"items": svc.geo.suggest_places(q, district=district or None, limit=limit)}


@app.post("/api/parse")
def parse_endpoint(req: ParseRequest) -> dict[str, Any]:
    svc = get_service()
    parsed = parse_listing_text(
        req.listing_text,
        explicit_address=req.address,
        explicit_district=req.district,
    )
    loc = svc.geo.resolve_location(
        address_text=req.address or parsed["address_query"],
        district=req.district or parsed["district"],
        ward_raw=parsed["ward_raw"],
        ward_2025=parsed["ward_2025"],
        use_nominatim=req.use_nominatim,
    )
    return {"parsed": parsed, "location": loc}


@app.post("/api/geocode")
def geocode_endpoint(req: GeocodeRequest) -> dict[str, Any]:
    svc = get_service()
    loc = svc.geo.resolve_location(
        address_text=req.address,
        district=req.district,
        ward_raw=req.ward,
        lat=req.lat,
        lon=req.lon,
        use_nominatim=req.use_nominatim,
    )
    return {"location": loc}


@app.post("/api/predict")
def predict_endpoint(req: PredictRequest) -> dict[str, Any]:
    svc = get_service()
    try:
        return svc.predict(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
