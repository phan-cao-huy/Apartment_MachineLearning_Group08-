# -*- coding: utf-8 -*-
"""Mô hình và dịch vụ suy luận định giá căn hộ Hà Nội (tái sử dụng cho API & CLI)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import BallTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from d_enrich import DISTRICT_COORDS  # noqa: E402
from geo_features import HanoiGeoEngine  # noqa: E402
from listing_parser import extract_ward_info, parse_listing_text  # noqa: E402
from splits import FEATURES  # noqa: E402

AREA_IDX = FEATURES.index("area_m2")
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"

FEATURE_LABELS_VI = {
    "area_m2": "Diện tích (m²)",
    "bedrooms": "Số phòng ngủ",
    "bathrooms": "Số phòng tắm / WC",
    "has_red_book": "Pháp lý (Sổ đỏ / hồng)",
    "interior_level": "Mức độ nội thất",
    "lat": "Vĩ độ (Bắc–Nam)",
    "lon": "Kinh độ (Đông–Tây)",
    "dist_center_km": "Khoảng cách tới Hồ Hoàn Kiếm (km)",
    "dist_metro_km": "Khoảng cách tới ga Metro (km)",
    "dist_school_km": "Khoảng cách tới trường học (km)",
    "dist_park_km": "Khoảng cách tới công viên (km)",
}


class HedonicOLSModel:
    """Hồi quy Hedonic log-tuyến tính chuẩn hóa (D.3 baseline)."""

    def __init__(self) -> None:
        self.pipe = make_pipeline(StandardScaler(), LinearRegression())

    @staticmethod
    def _transform(X: np.ndarray) -> np.ndarray:
        Z = np.asarray(X, dtype=np.float64).copy()
        Z[:, AREA_IDX] = np.log(np.maximum(Z[:, AREA_IDX], 1.0))
        return Z

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
        fit_kwargs = {"linearregression__sample_weight": sample_weight} if sample_weight is not None else {}
        self.pipe.fit(self._transform(X), y, **fit_kwargs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipe.predict(self._transform(X))


class ValuationService:
    """Dịch vụ định giá căn hộ: phân tích tin rao -> tọa độ OSM -> dự đoán đa mô hình & SHAP."""

    def __init__(self, models_dir: Path = MODELS_DIR, data_dir: Path = DATA_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.data_dir = Path(data_dir)
        self.bundle = joblib.load(self.models_dir / "models_bundle.joblib")
        self.metadata = json.loads((self.models_dir / "metadata.json").read_text(encoding="utf-8"))
        self.geo = HanoiGeoEngine(ward_centroids_path=self.data_dir / "ward_centroids.json")

        self.features: list[str] = list(self.bundle["features"])
        self.medians: np.ndarray = np.asarray(self.bundle["medians"], dtype=np.float64)
        self.models: dict[str, Any] = self.bundle["models"]
        self.model_meta: dict[str, dict] = self.bundle["model_meta"]
        self.residual_quantiles: dict[str, list[float]] = self.bundle["residual_quantiles"]
        self.ensemble_weights: dict[str, float] = self.bundle["ensemble_weights"]
        self.model_order: list[str] = self.bundle["model_order"]

        # Tải chỉ mục tin rao tương đồng gần đây
        comp_path = self.data_dir / "comparables.csv.gz"
        if comp_path.exists():
            self.comparables = pd.read_csv(comp_path, encoding="utf-8-sig")
            comp_coords = np.radians(self.comparables[["lat", "lon"]].to_numpy(dtype=float))
            self.comp_tree = BallTree(comp_coords, metric="haversine")
        else:
            self.comparables = pd.DataFrame()
            self.comp_tree = None

    def _predict_single_model(self, key: str, X_raw: np.ndarray, X_imp: np.ndarray) -> float:
        if key == "ensemble":
            return sum(
                w * float(self.models[m_key].predict(X_imp if m_key == "rf_sklearn" else X_raw)[0])
                for m_key, w in self.ensemble_weights.items()
            )
        model = self.models[key]
        X_in = X_raw if key in ("lightgbm", "xgboost", "hist_gb") else X_imp
        return float(model.predict(X_in)[0])

    def _explain_shap(self, X_raw: np.ndarray, feature_values: dict[str, float | None]) -> dict[str, Any]:
        xgb_model = self.models["xgboost"]
        contribs = xgb_model.get_booster().predict(xgb.DMatrix(X_raw), pred_contribs=True)[0]
        base_log = float(contribs[-1])
        shap_vals = contribs[:-1]
        total_log = base_log + float(np.sum(shap_vals))
        base_price = float(np.exp(base_log))
        items = []
        for idx, feat in enumerate(self.features):
            sv = float(shap_vals[idx])
            pct_effect = float(np.expm1(sv) * 100.0)
            val = feature_values.get(feat)
            items.append({
                "feature": feat,
                "label": FEATURE_LABELS_VI.get(feat, feat),
                "value": val,
                "shap_log": round(sv, 5),
                "pct_effect": round(pct_effect, 2),
            })
        items.sort(key=lambda x: abs(x["shap_log"]), reverse=True)
        return {
            "base_log_price": round(base_log, 4),
            "base_price_per_m2": round(base_price, 2),
            "xgb_pred_log_price": round(total_log, 4),
            "contributions": items,
        }

    def find_comparables(
        self,
        lat: float,
        lon: float,
        area_m2: float,
        district: str | None = None,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        if self.comp_tree is None or self.comparables.empty:
            return []
        k = min(250, len(self.comparables))
        dists, idxs = self.comp_tree.query(np.radians([[lat, lon]]), k=k)
        sub = self.comparables.iloc[idxs[0]].copy()
        sub["distance_km"] = dists[0] * 6371.0
        sub["area_diff_pct"] = np.abs(sub["area_m2"] - area_m2) / max(area_m2, 1.0)
        sub["district_mismatch"] = (
            (sub["District"].astype(str).str.casefold() != district.casefold()).astype(float)
            if district
            else 0.0
        )
        # Ưu tiên gần vị trí, cùng quận và tương đồng diện tích; loại các tin trùng hệt tiêu đề/diện tích/giá
        sub["rank_score"] = sub["distance_km"] + 4.5 * sub["area_diff_pct"] + 2.0 * sub["district_mismatch"]
        sub = sub.sort_values("rank_score").drop_duplicates(subset=["Title", "area_m2", "price_per_m2"]).head(limit)

        results: list[dict[str, Any]] = []
        for row in sub.itertuples(index=False):
            results.append({
                "title": "" if pd.isna(row.Title) else str(row.Title),
                "address": "" if pd.isna(row.Address) else str(row.Address),
                "district": str(row.District),
                "ward_2025": None if pd.isna(row.ward_2025) else str(row.ward_2025),
                "area_m2": round(float(row.area_m2), 1),
                "price_per_m2": round(float(row.price_per_m2), 2),
                "total_price_billion": round(float(row.price_per_m2) * float(row.area_m2) / 1000.0, 2),
                "bedrooms": None if pd.isna(row.bedrooms) else int(row.bedrooms),
                "bathrooms": None if pd.isna(row.bathrooms) else int(row.bathrooms),
                "lat": round(float(row.lat), 6),
                "lon": round(float(row.lon), 6),
                "geo_level": str(row.geo_level),
                "distance_km": round(float(row.distance_km), 2),
                "collected_at": str(row.collected_at),
            })
        return results

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        listing_text = (payload.get("listing_text") or "").strip()
        parsed = (
            parse_listing_text(
                listing_text,
                explicit_address=payload.get("address"),
                explicit_district=payload.get("district"),
            )
            if listing_text
            else {
                "clean_text": "",
                "stripped_price_mentions": [],
                "area_m2": None,
                "bedrooms": None,
                "bathrooms": None,
                "has_red_book": None,
                "interior_level": None,
                "district": payload.get("district"),
                "ward_raw": payload.get("ward"),
                "ward_2025": None,
                "ward_2025_method": "no_ward",
                "address_query": (payload.get("address") or "").strip(),
            }
        )

        # Tham số tường minh từ form sẽ ghi đè giá trị parse (nếu được truyền lên).
        def pick(key: str, default: Any = None) -> Any:
            val = payload.get(key)
            if val is not None and val != "":
                return val
            p_val = parsed.get(key)
            return default if p_val is None else p_val

        raw_area = pick("area_m2", None)
        area_assumed = raw_area is None
        area_m2 = float(70.0 if raw_area is None else raw_area)
        area_m2 = float(np.clip(area_m2, 15.0, 500.0))
        bedrooms_val = pick("bedrooms", None)
        bathrooms_val = pick("bathrooms", None)
        red_book_val = pick("has_red_book", None)
        interior_val = pick("interior_level", None)

        district = pick("district", None)
        ward_raw = payload.get("ward") or parsed.get("ward_raw")
        ward_2025 = parsed.get("ward_2025")
        address_query = (payload.get("address") or parsed.get("address_query") or "").strip()

        loc = self.geo.resolve_location(
            address_text=address_query,
            district=district,
            ward_raw=ward_raw,
            ward_2025=ward_2025,
            lat=payload.get("lat"),
            lon=payload.get("lon"),
            use_nominatim=bool(payload.get("use_nominatim", False)),
        )
        resolved_district = loc.get("district") or district
        if not ward_2025 and loc.get("matched_label") and loc.get("geo_level") in ("osm_street_cache", "osm_nominatim"):
            w_raw_loc, w_2025_loc, _ = extract_ward_info(loc["matched_label"])
            if w_raw_loc:
                ward_raw = ward_raw or w_raw_loc
            if w_2025_loc:
                ward_2025 = w_2025_loc
                parsed["ward_2025"] = w_2025_loc

        feature_map: dict[str, float | None] = {
            "area_m2": area_m2,
            "bedrooms": float(bedrooms_val) if bedrooms_val is not None else None,
            "bathrooms": float(bathrooms_val) if bathrooms_val is not None else None,
            "has_red_book": float(red_book_val) if red_book_val is not None else None,
            "interior_level": float(interior_val) if interior_val is not None else None,
            "lat": float(loc["lat"]),
            "lon": float(loc["lon"]),
            "dist_center_km": float(loc["dist_center_km"]),
            "dist_metro_km": float(loc["dist_metro_km"]),
            "dist_school_km": float(loc["dist_school_km"]),
            "dist_park_km": float(loc["dist_park_km"]),
        }

        X_raw = np.array(
            [[np.nan if feature_map[f] is None else float(feature_map[f]) for f in self.features]],
            dtype=np.float32,
        )
        X_imp = np.where(np.isnan(X_raw), self.medians, X_raw).astype(np.float64)

        selected_model = payload.get("model", "ensemble")
        if selected_model not in self.model_meta:
            selected_model = "ensemble"

        all_predictions: list[dict[str, Any]] = []
        selected_result: dict[str, Any] | None = None
        for m_key in self.model_order:
            log_pred = self._predict_single_model(m_key, X_raw, X_imp)
            price_m2 = float(np.exp(log_pred))
            total_billion = price_m2 * area_m2 / 1000.0
            q_low, q_high = self.residual_quantiles[m_key]
            low_m2 = float(np.exp(log_pred + q_low))
            high_m2 = float(np.exp(log_pred + q_high))
            meta = self.model_meta[m_key]
            row = {
                "model_key": m_key,
                "name": meta["name"],
                "group": meta["group"],
                "note": meta["note"],
                "rmse_log": meta["rmse_log"],
                "mape_price_pct": meta["mape_price_pct"],
                "log_price_m2": round(log_pred, 4),
                "price_per_m2": round(price_m2, 2),
                "total_price_billion": round(total_billion, 3),
                "range_per_m2": [round(low_m2, 2), round(high_m2, 2)],
                "range_total_billion": [round(low_m2 * area_m2 / 1000.0, 3), round(high_m2 * area_m2 / 1000.0, 3)],
                "is_selected": m_key == selected_model,
            }
            all_predictions.append(row)
            if m_key == selected_model:
                selected_result = row

        shap_info = self._explain_shap(X_raw, feature_map)
        comparables = self.find_comparables(
            lat=loc["lat"],
            lon=loc["lon"],
            area_m2=area_m2,
            district=resolved_district,
            limit=6,
        )

        return {
            "primary_output": selected_result,
            "all_models": all_predictions,
            "parsed_listing": {
                **parsed,
                "resolved_district": resolved_district,
                "effective_features": {
                    "area_m2": area_m2,
                    "area_assumed": area_assumed,
                    "bedrooms": bedrooms_val,
                    "bathrooms": bathrooms_val,
                    "has_red_book": red_book_val,
                    "interior_level": interior_val,
                },
            },
            "location": loc,
            "shap": shap_info,
            "comparables": comparables,
            "district_benchmark": self.metadata.get("district_summary", {}).get(resolved_district or ""),
            "districts_available": sorted(DISTRICT_COORDS.keys()),
        }
