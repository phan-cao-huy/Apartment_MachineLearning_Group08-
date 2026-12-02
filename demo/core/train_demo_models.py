# -*- coding: utf-8 -*-
"""Huấn luyện và đóng gói toàn bộ mô hình định giá căn hộ Hà Nội cho bản demo sản phẩm."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ensemble_boosting import GradientBoostingRegressorCustom as MyGB  # noqa: E402
from forest import RandomForestRegressor as MyRF  # noqa: E402
from splits import FEATURES, load_hanoi, metrics, prepare_hanoi_splits, to_xy  # noqa: E402
from valuation_models import HedonicOLSModel  # noqa: E402
from xgb_custom import XGBRegressorCustom as MyXGB  # noqa: E402

DATA_PATH = ROOT_DIR.parent / "DeTai5_HanoiApt/data/hanoi_apt_d2_review.csv"
MODELS_OUT_DIR = ROOT_DIR / "models"
DATA_OUT_DIR = ROOT_DIR / "data"


def export_ward_centroids(df: pd.DataFrame, out_path: Path) -> int:
    sub = df[df["geo_level"].isin(["osm_street_approx", "ward_mean"])].dropna(subset=["lat", "lon", "District"])
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for col in ("ward_raw", "ward_2025"):
        if col not in sub:
            continue
        grp = (
            sub.dropna(subset=[col])
            .groupby(["District", col], as_index=False)
            .agg(lat=("lat", "mean"), lon=("lon", "mean"), n=("lat", "size"))
        )
        for r in grp.itertuples(index=False):
            key = (str(r.District).strip().casefold(), str(getattr(r, col)).strip().casefold())
            if key not in seen and key[1]:
                seen.add(key)
                rows.append({
                    "district": str(r.District).strip(),
                    "ward": str(getattr(r, col)).strip(),
                    "lat": round(float(r.lat), 6),
                    "lon": round(float(r.lon), 6),
                    "n": int(r.n),
                })
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(rows)


def export_comparables(df: pd.DataFrame, out_path: Path, days: int = 60, max_rows: int = 25000) -> int:
    anchor = df["collected_at"].max()
    recent = df[df["collected_at"] >= anchor - pd.Timedelta(days=days)].copy()
    if len(recent) > max_rows:
        recent = recent.sort_values("collected_at").tail(max_rows)
    cols = [
        "Title", "Address", "District", "ward_raw", "ward_2025",
        "area_m2", "price_per_m2", "bedrooms", "bathrooms",
        "has_red_book", "interior_level", "lat", "lon", "geo_level", "collected_at",
    ]
    keep = recent[cols].copy()
    keep["collected_at"] = keep["collected_at"].dt.strftime("%Y-%m-%d")
    keep.to_csv(out_path, index=False, encoding="utf-8-sig", compression="gzip")
    return len(keep)


def export_street_gazetteer(df: pd.DataFrame, out_path: Path) -> int:
    osm = df[df["geo_level"] == "osm_street_approx"].dropna(subset=["Address", "District", "lat", "lon"])
    grp = (
        osm.groupby(["Address", "District"], as_index=False)
        .agg(lat=("lat", "mean"), lon=("lon", "mean"), n=("lat", "size"))
        .sort_values("n", ascending=False)
    )
    grp["lat"] = grp["lat"].round(6)
    grp["lon"] = grp["lon"].round(6)
    grp.to_csv(out_path, index=False, encoding="utf-8-sig")
    return len(grp)


def eval_entry(y_true: np.ndarray, y_pred: np.ndarray, fit_seconds: float, display_name: str, group: str, note: str) -> tuple[dict, list[float]]:
    m = metrics(y_true, y_pred)
    err = y_true - y_pred  # y_true = y_pred + err -> exp(y_pred + q)
    q15, q85 = np.quantile(err, [0.15, 0.85])
    bias_log = float(np.mean(y_pred - y_true))
    info = {
        "name": display_name,
        "group": group,
        "note": note,
        "rmse_log": round(m["rmse_log"], 5),
        "mape_log_pct": round(m["mape_log_pct"], 3),
        "mape_price_pct": round(m["mape_price_pct"], 2),
        "bias_log": round(bias_log, 5),
        "fit_seconds": round(fit_seconds, 2),
    }
    return info, [float(q15), float(q85)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA_PATH, help="Đường dẫn tới CSV dữ liệu đã làm giàu vị trí")
    args = ap.parse_args()
    data_path = args.data.resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu huấn luyện tại {data_path}. Truyền --data <đường_dẫn_csv>.")

    MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Đọc dữ liệu từ {data_path} ...")
    df = load_hanoi(data_path)
    train, test, _ = prepare_hanoi_splits(df)
    X, y = to_xy(train)
    Xt, yt = to_xy(test)

    # Trọng số thời gian (half-life = 45 ngày) để bám sát mặt bằng giá hiện hành 2026
    days_ago = (train["collected_at"].max() - train["collected_at"]).dt.total_seconds() / 86400.0
    weights = np.exp(-np.log(2.0) * days_ago.to_numpy(dtype=np.float64) / 45.0)

    medians = np.nanmedian(X, axis=0).astype(np.float64)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    X_imp = np.where(np.isnan(X), medians, X).astype(np.float64)
    Xt_imp = np.where(np.isnan(Xt), medians, Xt).astype(np.float64)

    recent_idx = np.argsort(train["collected_at"].to_numpy())[-10000:]

    models: dict[str, object] = {}
    model_meta: dict[str, dict] = {}
    residual_quantiles: dict[str, list[float]] = {}
    preds: dict[str, np.ndarray] = {}

    # 1. Hedonic OLS (baseline)
    t0 = time.perf_counter()
    m_ols = HedonicOLSModel().fit(X_imp, y, sample_weight=weights)
    preds["hedonic_ols"] = m_ols.predict(Xt_imp)
    models["hedonic_ols"] = m_ols
    model_meta["hedonic_ols"], residual_quantiles["hedonic_ols"] = eval_entry(
        yt, preds["hedonic_ols"], time.perf_counter() - t0,
        "Hedonic OLS (Tuyến tính log)", "baseline",
        "Hồi quy log-tuyến tính chuẩn hóa (mốc tham chiếu phần D.3).",
    )

    # 2. Random Forest (sklearn)
    t0 = time.perf_counter()
    m_rf = RandomForestRegressor(
        n_estimators=150, max_depth=16, min_samples_leaf=8,
        max_features=max(1, len(FEATURES) // 3), n_jobs=4, random_state=42,
    ).fit(X_imp, y, sample_weight=weights)
    preds["rf_sklearn"] = m_rf.predict(Xt_imp)
    models["rf_sklearn"] = m_rf
    model_meta["rf_sklearn"], residual_quantiles["rf_sklearn"] = eval_entry(
        yt, preds["rf_sklearn"], time.perf_counter() - t0,
        "Random Forest (sklearn)", "thư viện",
        "150 cây ngẫu nhiên, giảm phương sai bằng bootstrap + lấy mẫu đặc trưng.",
    )

    # 3. HistGradientBoosting (sklearn)
    t0 = time.perf_counter()
    m_hgb = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.07, max_depth=7, min_samples_leaf=20,
        l2_regularization=1.0, random_state=42,
    ).fit(X, y, sample_weight=weights)
    preds["hist_gb"] = m_hgb.predict(Xt)
    models["hist_gb"] = m_hgb
    model_meta["hist_gb"], residual_quantiles["hist_gb"] = eval_entry(
        yt, preds["hist_gb"], time.perf_counter() - t0,
        "Gradient Boosting (HistGB sklearn)", "thư viện",
        "Tăng cường gradient dùng histogram, xử lý trực tiếp giá trị thiếu.",
    )

    # 4. XGBoost (thư viện)
    t0 = time.perf_counter()
    m_xgb = xgb.XGBRegressor(
        n_estimators=500, learning_rate=0.06, max_depth=7, min_child_weight=5,
        subsample=0.85, colsample_bytree=0.9, reg_lambda=1.5,
        tree_method="hist", n_jobs=4, random_state=42,
    ).fit(X, y, sample_weight=weights)
    preds["xgboost"] = m_xgb.predict(Xt)
    models["xgboost"] = m_xgb
    model_meta["xgboost"], residual_quantiles["xgboost"] = eval_entry(
        yt, preds["xgboost"], time.perf_counter() - t0,
        "XGBoost (Thư viện)", "thư viện",
        "Boosting bậc hai có chính quy hóa L2; hỗ trợ TreeSHAP giải thích từng căn.",
    )

    # 5. LightGBM (thư viện)
    t0 = time.perf_counter()
    m_lgb = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.06, max_depth=7, num_leaves=63,
        min_child_samples=20, subsample=0.85, colsample_bytree=0.9,
        reg_lambda=1.5, n_jobs=4, random_state=42, verbose=-1,
    ).fit(X, y, sample_weight=weights)
    preds["lightgbm"] = m_lgb.predict(Xt)
    models["lightgbm"] = m_lgb
    model_meta["lightgbm"], residual_quantiles["lightgbm"] = eval_entry(
        yt, preds["lightgbm"], time.perf_counter() - t0,
        "LightGBM (Thư viện)", "thư viện",
        "Gradient Boosting theo lá (leaf-wise), RMSE thấp nhất trong nhóm mô hình đơn.",
    )

    # 6. Ensemble đề xuất (0.45 LightGBM + 0.45 XGBoost + 0.10 Random Forest)
    preds["ensemble"] = 0.45 * preds["lightgbm"] + 0.45 * preds["xgboost"] + 0.10 * preds["rf_sklearn"]
    model_meta["ensemble"], residual_quantiles["ensemble"] = eval_entry(
        yt, preds["ensemble"], 0.0,
        "Ensemble Tổ hợp (LGBM + XGB + RF)", "tổ hợp",
        "Kết hợp Boosting giảm độ chệch (90%) và Random Forest giảm phương sai (10%).",
    )

    # 7. Các mô hình nhóm TỰ CÀI từ src/ (huấn luyện trên 10.000 tin gần nhất)
    t0 = time.perf_counter()
    m_my_rf = MyRF(
        n_estimators=25, max_depth=12, min_samples_leaf=10,
        max_features=4, n_jobs=4, random_state=42,
    ).fit(X_imp[recent_idx], y[recent_idx])
    preds["rf_custom"] = m_my_rf.predict(Xt_imp)
    models["rf_custom"] = m_my_rf
    model_meta["rf_custom"], residual_quantiles["rf_custom"] = eval_entry(
        yt, preds["rf_custom"], time.perf_counter() - t0,
        "RF tự cài (src/forest.py)", "tự cài",
        "Cài đặt từ đầu bằng CART (A.2), huấn luyện trên 10.000 tin gần nhất.",
    )

    t0 = time.perf_counter()
    m_my_gb = MyGB(
        n_estimators=40, learning_rate=0.1, max_depth=4,
        subsample=0.8, loss="huber", random_state=42,
    ).fit(X_imp[recent_idx], y[recent_idx])
    preds["gb_custom"] = m_my_gb.predict(Xt_imp)
    models["gb_custom"] = m_my_gb
    model_meta["gb_custom"], residual_quantiles["gb_custom"] = eval_entry(
        yt, preds["gb_custom"], time.perf_counter() - t0,
        "GB Huber tự cài (src/ensemble_boosting.py)", "tự cài",
        "Gradient Boosting mất mát Huber tự cài (A.3), huấn luyện trên 10.000 tin gần nhất.",
    )

    t0 = time.perf_counter()
    m_my_xgb = MyXGB(
        n_estimators=40, max_depth=5, learning_rate=0.1,
        reg_lambda=1.0, min_child_weight=10.0,
    ).fit(X_imp[recent_idx], y[recent_idx])
    preds["xgb_custom"] = m_my_xgb.predict(Xt_imp)
    models["xgb_custom"] = m_my_xgb
    model_meta["xgb_custom"], residual_quantiles["xgb_custom"] = eval_entry(
        yt, preds["xgb_custom"], time.perf_counter() - t0,
        "XGBoost tự cài (src/xgb_custom.py)", "tự cài",
        "Boosting bậc hai Newton-Taylor tự cài (A.4/B.4), 10.000 tin gần nhất.",
    )

    # Tính SHAP toàn cục trên tập test
    sv = m_xgb.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[:, :-1]
    mean_abs_shap = {f: round(float(v), 5) for f, v in zip(FEATURES, np.abs(sv).mean(axis=0))}

    # Thống kê tham chiếu theo quận ở 60 ngày gần nhất
    recent_anchor = df["collected_at"].max() - pd.Timedelta(days=60)
    recent_df = df[df["collected_at"] >= recent_anchor]
    district_stats = (
        recent_df.groupby("District")
        .agg(n=("price_per_m2", "size"), median_price=("price_per_m2", "median"))
        .sort_values("n", ascending=False)
    )
    district_summary = {
        str(k): {"n": int(v.n), "median_price": round(float(v.median_price), 1)}
        for k, v in district_stats.iterrows()
    }

    bundle = {
        "features": list(FEATURES),
        "medians": medians,
        "models": models,
        "model_meta": model_meta,
        "residual_quantiles": residual_quantiles,
        "ensemble_weights": {"lightgbm": 0.45, "xgboost": 0.45, "rf_sklearn": 0.10},
        "model_order": [
            "ensemble", "lightgbm", "xgboost", "hist_gb", "rf_sklearn",
            "rf_custom", "xgb_custom", "gb_custom", "hedonic_ols",
        ],
    }
    joblib.dump(bundle, MODELS_OUT_DIR / "models_bundle.joblib", compress=3)

    n_wards = export_ward_centroids(df, DATA_OUT_DIR / "ward_centroids.json")
    n_comp = export_comparables(df, DATA_OUT_DIR / "comparables.csv.gz")
    export_street_gazetteer(df, DATA_OUT_DIR / "street_gazetteer.csv")

    metadata = {
        "dataset": data_path.name,
        "train_rows": len(train),
        "test_rows": len(test),
        "date_min": str(df["collected_at"].min().date()),
        "date_max": str(df["collected_at"].max().date()),
        "recency_half_life_days": 45,
        "features": list(FEATURES),
        "global_shap_mean_abs": mean_abs_shap,
        "ward_centroids_count": n_wards,
        "comparables_count": n_comp,
        "district_summary": district_summary,
        "models": model_meta,
    }
    (MODELS_OUT_DIR / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== TỔNG KẾT MÔ HÌNH DEMO (tập kiểm tra tuần cuối) ===")
    for k in bundle["model_order"]:
        info = model_meta[k]
        print(f"  {info['name']:42s} | RMSE={info['rmse_log']:.4f} | MAPE={info['mape_price_pct']:.2f}% | bias={info['bias_log']:+.4f}")
    print(f"Đã lưu mô hình vào {MODELS_OUT_DIR} và chỉ mục không gian vào {DATA_OUT_DIR} ({n_wards} ward centroids, {n_comp} comparables).")


if __name__ == "__main__":
    main()
