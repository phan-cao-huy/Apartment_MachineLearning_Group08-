# -*- coding: utf-8 -*-
"""
run_d3_compare.py - D.3 (FILE MỚI): so sánh hồi quy hedonic, rừng ngẫu nhiên, tăng cường gradient,
mỗi họ mô hình có cả bản NHÓM TỰ CÀI và bản THƯ VIỆN, trên CÙNG đặc trưng, CÙNG chia tập (splits.py).

Vì sao cần file này: đề D.3 yêu cầu "hồi quy hedonic tuyến tính, rừng ngẫu nhiên và tăng cường gradient
(cài đặt của nhóm và thư viện)". Mã hiện có chỉ rời rạc:
  - notebook D3_D5: OLS + RF của sklearn + GB tự cài (huấn luyện trên 12-15 nghìn dòng), KHÔNG có RF tự cài (forest.py),
    không có GB thư viện cùng tham số, và dùng bộ đặc trưng khác run_huy_d.py;
  - run_huy_d.py: chỉ XGBoost/LightGBM thư viện.
Ở đây các cặp (tự cài, thư viện) dùng siêu tham số khớp nhau và cùng một tập con huấn luyện (--custom-rows) để so công bằng
(bản tự cài chạy chậm); các mô hình thư viện có thêm dòng "toàn bộ train".

Chạy:  python run_d3_compare.py --data hanoi_apt_final.csv --output d3_model_comparison.json
Thử nhanh:  python run_d3_compare.py --custom-rows 3000 --n-trees 10 --n-boost 20 --seeds 42 43
Cần các file: cart.py, forest.py, ensemble_boosting.py, xgb_custom.py, splits.py cùng thư mục (hoặc ../src).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor as SkGB
from sklearn.ensemble import RandomForestRegressor as SkRF
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "src", HERE.parent):
    sys.path.insert(0, str(_p))
from splits import (FEATURES, SpatialBlockCV, audit_split, dataset_digest, load_hanoi,
                    metrics, prepare_hanoi_splits, to_xy)  # noqa: E402
from forest import RandomForestRegressor as MyRF  # noqa: E402
from ensemble_boosting import GradientBoostingRegressorCustom as MyGB  # noqa: E402
from xgb_custom import XGBRegressorCustom as MyXGB  # noqa: E402

AREA_IDX = FEATURES.index("area_m2")


class Mean:
    def fit(self, X, y):
        self.m = float(np.mean(y)); return self

    def predict(self, X):
        return np.full(len(X), self.m)


class Hedonic:
    """Hedonic log-tuyến tính: log(giá/m2) ~ log(diện tích) + đặc trưng còn lại (chuẩn hóa)."""

    def fit(self, X, y):
        self.p = make_pipeline(StandardScaler(), LinearRegression()).fit(self._t(X), y); return self

    @staticmethod
    def _t(X):
        Z = X.copy(); Z[:, AREA_IDX] = np.log(Z[:, AREA_IDX]); return Z

    def predict(self, X):
        return self.p.predict(self._t(X))


def build_models(seed, n_trees, n_boost, threads=1):
    rf = dict(n_estimators=n_trees, max_depth=15, min_samples_leaf=10, max_features=max(1, len(FEATURES) // 3))
    gb = dict(n_estimators=n_boost, learning_rate=0.1, max_depth=4, subsample=0.8)
    return {
        # name: (nhóm, hàm tạo, ngẫu nhiên?)
        "Mean (baseline)":                   ("baseline", lambda: Mean(), False),
        "Hedonic OLS":                       ("thư viện", lambda: Hedonic(), False),
        "RF tự cài (forest.py)":             ("tự cài", lambda: MyRF(**rf, random_state=seed), True),
        "RF sklearn":                        ("thư viện", lambda: SkRF(**rf, random_state=seed, n_jobs=threads), True),
        "GB tự cài (MSE)":                   ("tự cài", lambda: MyGB(**gb, loss="mse", random_state=seed), True),
        "GB sklearn (MSE)":                  ("thư viện", lambda: SkGB(**gb, loss="squared_error", random_state=seed), True),
        "GB tự cài (Huber)":                 ("tự cài", lambda: MyGB(**gb, loss="huber", alpha=0.9, random_state=seed), True),
        "GB sklearn (Huber)":                ("thư viện", lambda: SkGB(**gb, loss="huber", alpha=0.9, random_state=seed), True),
        "XGBoost tự cài (exact, Newton)":    ("tự cài", lambda: MyXGB(n_estimators=n_boost, max_depth=4, learning_rate=0.1, reg_lambda=1.0), False),
        "XGBoost thư viện (exact)":          ("thư viện", lambda: xgb.XGBRegressor(n_estimators=n_boost, max_depth=4, learning_rate=0.1, reg_lambda=1.0,
                                                                                   tree_method="exact", n_jobs=threads, random_state=seed), False),
        "LightGBM thư viện":                 ("thư viện", lambda: lgb.LGBMRegressor(n_estimators=n_boost, max_depth=4, num_leaves=15, learning_rate=0.1,
                                                                                    verbose=-1, n_jobs=threads, random_state=seed), False),
    }


def impute(Xtr, *others):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    f = lambda A: np.where(np.isnan(A), med, A).astype(np.float64)   # noqa: E731
    return (f(Xtr), *[f(o) for o in others])


def subsample(n_total, n_keep, seed):
    if n_keep is None or n_keep >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, n_keep, replace=False))


def run_one(make, Xtr, ytr, Xev, yev):
    t0 = time.perf_counter()
    model = make().fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    return metrics(yev, np.asarray(model.predict(Xev), dtype=float)), fit_s


def agg(rows, key):
    v = np.array([r[key] for r in rows])
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE.parent / "data/hanoi_apt_final.csv")
    ap.add_argument("--output", type=Path, default=HERE.parent / "artifacts/tables/d3_model_comparison.json")
    ap.add_argument("--custom-rows", type=int, default=30000, help="số dòng train cho cả mô hình tự cài và thư viện (so khớp)")
    ap.add_argument("--n-trees", type=int, default=100)
    ap.add_argument("--n-boost", type=int, default=200)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--no-cv", action="store_true", help="bỏ CV khối không gian, chỉ chạy test tuần cuối")
    a = ap.parse_args()
    if min(a.custom_rows, a.n_trees, a.n_boost, a.threads) < 1:
        ap.error("custom-rows, n-trees, n-boost và threads phải dương.")

    df = load_hanoi(a.data)
    train, test, folds = prepare_hanoi_splits(df)
    groups = SpatialBlockCV().build_groups(train)
    audit = audit_split(train, test, folds, groups)
    print("Kiểm toán:", json.dumps(audit, ensure_ascii=False))
    X, y = to_xy(train)
    Xt, yt = to_xy(test)
    names = list(build_models(0, a.n_trees, a.n_boost))

    results = {n: {"group": build_models(0, 1, 1)[n][0], "cv": [], "cv_fit_s": [], "test": [], "test_fit_s": []} for n in names}
    full_rows = ["Hedonic OLS", "RF sklearn", "GB sklearn (MSE)", "XGBoost thư viện (exact)", "LightGBM thư viện"]
    for n in full_rows:
        results[n + " [toàn bộ train]"] = {"group": "thư viện", "cv": [], "cv_fit_s": [], "test": [], "test_fit_s": []}

    if not a.no_cv:
        for k, (tr, va) in enumerate(folds):
            sub = tr[subsample(len(tr), a.custom_rows, k)]
            Xa, Xv = impute(X[sub], X[va])
            Xf, Xv_f = impute(X[tr], X[va])
            for name, (_, make, _) in build_models(42, a.n_trees, a.n_boost, a.threads).items():
                m, s = run_one(make, Xa, y[sub], Xv, y[va])
                results[name]["cv"].append(m); results[name]["cv_fit_s"].append(s)
                if name in full_rows:
                    m, s = run_one(make, Xf, y[tr], Xv_f, y[va])
                    results[name + " [toàn bộ train]"]["cv"].append(m); results[name + " [toàn bộ train]"]["cv_fit_s"].append(s)
            print(f"  fold {k + 1}/{len(folds)} xong", flush=True)

    for seed in a.seeds:
        sub = subsample(len(X), a.custom_rows, seed)
        Xa, Xte = impute(X[sub], Xt)
        Xf, Xte_f = impute(X, Xt)
        for name, (_, make, _) in build_models(seed, a.n_trees, a.n_boost, a.threads).items():
            m, s = run_one(make, Xa, y[sub], Xte, yt)
            results[name]["test"].append(m); results[name]["test_fit_s"].append(s)
            if name in full_rows:
                m, s = run_one(make, Xf, y, Xte_f, yt)
                results[name + " [toàn bộ train]"]["test"].append(m); results[name + " [toàn bộ train]"]["test_fit_s"].append(s)
        print(f"  seed {seed} xong", flush=True)

    table = {}
    for name, r in results.items():
        row = {"group": r["group"]}
        if r["cv"]:
            for key in ("rmse_log", "mape_log_pct", "mape_price_pct"):
                row[f"cv_{key}"] = agg(r["cv"], key)
        for key in ("rmse_log", "mape_log_pct", "mape_price_pct"):
            row[f"test_{key}"] = agg(r["test"], key)
        row["mean_fit_seconds"] = float(np.mean(r["test_fit_s"]))
        table[name] = row

    print("\n%-38s %-9s %-22s %-22s %-22s %8s" % ("Mô hình", "nhóm", "CV RMSE(log)", "Test RMSE(log)", "Test MAPE giá %", "fit(s)"))
    for name, row in table.items():
        cv = "%.4f ± %.4f" % row["cv_rmse_log"] if "cv_rmse_log" in row else "-"
        print("%-38s %-9s %-22s %-22s %-22s %8.1f" % (name, row["group"], cv, "%.4f ± %.4f" % row["test_rmse_log"],
                                                      "%.2f ± %.2f" % row["test_mape_price_pct"], row["mean_fit_seconds"]))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"audit": audit, "dataset_sha256": dataset_digest(a.data),
                                    "features": list(FEATURES), "custom_rows": a.custom_rows,
                                    "n_trees": a.n_trees, "n_boost": a.n_boost, "seeds": a.seeds, "threads": a.threads,
                                    "table": table, "raw": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Đã lưu ->", a.output)


if __name__ == "__main__":
    main()
