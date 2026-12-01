# -*- coding: utf-8 -*-
"""D.4: so sánh Grid, Random và Optuna TPE trên cùng miền tham số XGBoost.

Các phương pháp dùng cùng số lượt, fold, số luồng và giới hạn số vòng.
Một nhóm con trong train dùng để dừng sớm, validation để chấm cấu hình.
Thử nhanh: python notebooks/run_huy_d.py --max-rows 12000 --budget 9 --seeds 42 --threads 2
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import sklearn
import xgboost as xgb
import lightgbm as lgb
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "src", HERE.parent):
    sys.path.insert(0, str(_p))
from splits import (FEATURES, SpatialBlockCV, audit_split, dataset_digest, load_hanoi,
                    metrics, prepare_hanoi_splits, to_xy)  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
MAX_ROUNDS, PATIENCE = 400, 20
DEFAULTS = {"learning_rate": 0.1, "max_depth": 6, "min_child_weight": 3,
            "subsample": 0.85, "colsample_bytree": 0.9, "reg_lambda": 1.0}
# (kiểu, thấp, cao)
SPACE = {"learning_rate": ("float_log", 0.03, 0.30), "max_depth": ("int", 3, 9),
         "min_child_weight": ("float_log", 1, 30)}


def xgb_params(p, seed, threads):
    return {"objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist", "seed": seed,
            "nthread": threads, "eta": p["learning_rate"], "max_depth": int(p["max_depth"]),
            "min_child_weight": p["min_child_weight"], "subsample": p["subsample"],
            "colsample_bytree": p["colsample_bytree"], "reg_lambda": p["reg_lambda"]}


# ---------- các cách lấy mẫu cấu hình ----------
def sample_random(rng):
    out = {}
    for k, (kind, lo, hi) in SPACE.items():
        if kind == "int":
            out[k] = int(rng.integers(lo, hi + 1))
        else:
            out[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return out


def grid_points(budget):
    if budget % 9:
        raise SystemExit("Với lưới 3x3xk, --budget phải chia hết cho 9 (vd 9, 18, 27, 36).")
    k = budget // 9
    mcw = np.geomspace(1, 30, k).tolist() if k > 1 else [5]
    axes = {"learning_rate": [0.03, 0.1, 0.3], "max_depth": [3, 6, 9], "min_child_weight": mcw}
    return [{**DEFAULTS, **dict(zip(axes, v))} for v in itertools.product(*axes.values())]


class Evaluator:
    """Đánh giá một cấu hình bằng CV khối không gian; dừng sớm trên khối con của phần train."""

    def __init__(self, X, y, groups, folds, threads, es_frac=0.15):
        self.threads, self.X, self.y = threads, X, y
        self.parts = []
        for tr, va in folds:
            gss = GroupShuffleSplit(n_splits=1, test_size=es_frac, random_state=0)
            fit, es = next(gss.split(tr, groups=groups[tr]))
            fit, es = tr[fit], tr[es]
            self.parts.append((xgb.DMatrix(X[fit], label=y[fit], nthread=threads),
                               xgb.DMatrix(X[es], label=y[es], nthread=threads),
                               xgb.DMatrix(X[va], label=y[va], nthread=threads), y[va], fit, es, va))

    def cv(self, params, seed, early=True):
        scores, rounds, trained_rounds = [], [], []
        for dfit, des, dval, yva, *_ in self.parts:
            p = xgb_params(params, seed, self.threads)
            if early:
                m = xgb.train(p, dfit, MAX_ROUNDS, evals=[(des, "es")], early_stopping_rounds=PATIENCE, verbose_eval=False)
                pred = m.predict(dval, iteration_range=(0, m.best_iteration + 1))
                rounds.append(m.best_iteration + 1)
            else:
                m = xgb.train(p, dfit, MAX_ROUNDS, verbose_eval=False)
                pred = m.predict(dval)
                rounds.append(MAX_ROUNDS)
            scores.append(float(np.sqrt(np.mean((pred - yva) ** 2))))
            trained_rounds.append(m.num_boosted_rounds())
        return {"params": params, "cv_rmse_log": float(np.mean(scores)), "fold_rmse_log": scores,
                "fold_rounds": rounds, "fold_trained_rounds": trained_rounds,
                "rounds": int(np.median(rounds))}

    def lightgbm_default(self):
        scores, rounds = [], []
        prm = {"objective": "regression", "metric": "rmse", "learning_rate": 0.1, "num_leaves": 31,
               "max_depth": 6, "num_threads": self.threads, "verbosity": -1, "seed": SEEDS[0]}
        for *_, yva, fit, es, va in self.parts:
            m = lgb.train(prm, lgb.Dataset(self.X[fit], label=self.y[fit]), MAX_ROUNDS,
                          valid_sets=[lgb.Dataset(self.X[es], label=self.y[es])],
                          callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
            scores.append(float(np.sqrt(np.mean((m.predict(self.X[va], num_iteration=m.best_iteration) - yva) ** 2))))
            rounds.append(m.best_iteration)
        return prm, scores, int(np.median(rounds))


def run_search(ev, method, seed, budget):
    t0, trials = time.perf_counter(), []

    def evaluate(params):
        r = ev.cv(params, seed)
        trials.append(r)
        return r["cv_rmse_log"]

    if method == "grid":
        for p in grid_points(budget):
            evaluate(p)
    elif method == "random":
        rng = np.random.default_rng(seed)
        for _ in range(budget):
            evaluate({**DEFAULTS, **sample_random(rng)})
    elif method == "tpe":
        def obj(trial):
            p = {}
            for k, (kind, lo, hi) in SPACE.items():
                if kind.startswith("int"):
                    p[k] = trial.suggest_int(k, lo, hi, log=kind.endswith("log"))
                else:
                    p[k] = trial.suggest_float(k, lo, hi, log=kind.endswith("log"))
            return evaluate({**DEFAULTS, **p})
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=max(5, budget // 4)))
        study.optimize(obj, n_trials=budget)
    curve = np.minimum.accumulate([t["cv_rmse_log"] for t in trials]).tolist()
    return {"seed": seed, "method": method, "seconds": time.perf_counter() - t0, "n_evaluations": len(trials),
            "total_trained_rounds": sum(sum(trial["fold_trained_rounds"]) for trial in trials),
            "best": min(trials, key=lambda t: t["cv_rmse_log"]), "best_so_far": curve, "trials": trials}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE.parent / "data/hanoi_apt_final.csv")
    ap.add_argument("--output", type=Path, default=HERE.parent / "artifacts/tables/d4_search_results.json")
    ap.add_argument("--budget", type=int, default=27)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-rows", type=int, default=None, help="chỉ để chạy thử nhanh")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.budget < 9 or a.budget % 9 or a.threads < 1 or (a.max_rows is not None and a.max_rows < 1):
        ap.error("Ngân sách phải là bội dương của 9, threads và max-rows phải dương.")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    df = load_hanoi(a.data)
    if a.max_rows and a.max_rows < len(df):
        df = df.sample(a.max_rows, random_state=0).sort_index().reset_index(drop=True)
    train, test, folds = prepare_hanoi_splits(df)
    groups = SpatialBlockCV().build_groups(train)
    audit = audit_split(train, test, folds, groups)
    print("Kiểm toán chia tập:", json.dumps(audit, ensure_ascii=False))
    X, y = to_xy(train)
    Xt, yt = to_xy(test)
    ev = Evaluator(X, y, groups, folds, a.threads)
    dtrain, dtest = xgb.DMatrix(X, label=y, nthread=a.threads), xgb.DMatrix(Xt, nthread=a.threads)

    def test_xgb(best, seed):
        m = xgb.train(xgb_params(best["params"], seed, a.threads), dtrain, best["rounds"])
        return metrics(yt, m.predict(dtest))

    # --- đường cơ sở ---
    d_es, d_fix = ev.cv(DEFAULTS, SEEDS[0], True), ev.cv(DEFAULTS, SEEDS[0], False)
    lprm, lscores, lrounds = ev.lightgbm_default()
    lm = lgb.train(lprm, lgb.Dataset(X, label=y), lrounds)
    baseline = {
        "mean_log_price": metrics(yt, y.mean()),
        "xgboost_default_early_stopping": {**d_es, **test_xgb(d_es, SEEDS[0])},
        "xgboost_default_fixed_rounds": d_fix,
        "lightgbm_default": {"cv_rmse_log": float(np.mean(lscores)), "rounds": lrounds, **metrics(yt, lm.predict(Xt))},
    }
    print("Baseline:", json.dumps({k: v.get("cv_rmse_log", v.get("rmse_log")) for k, v in baseline.items()}))

    # --- tìm kiếm ---
    methods, runs = ("grid", "random", "tpe"), []
    for seed in a.seeds:
        for method in methods:
            r = run_search(ev, method, seed, a.budget)
            r["test"] = test_xgb(r["best"], seed)
            runs.append(r)
            print(f"{method:6s} seed={seed}: CV RMSE={r['best']['cv_rmse_log']:.5f} | test RMSE={r['test']['rmse_log']:.5f} "
                  f"| {r['seconds']:.0f}s", flush=True)

    summary = {}
    for m in methods:
        sel = [r for r in runs if r["method"] == m]
        cv = [r["best"]["cv_rmse_log"] for r in sel]
        summary[m] = {
            "mean_cv_rmse_log": float(np.mean(cv)), "sd_cv_rmse_log": float(np.std(cv, ddof=1)) if len(cv) > 1 else None,
            "mean_search_seconds": float(np.mean([r["seconds"] for r in sel])),
            "mean_total_trained_rounds": float(np.mean([r["total_trained_rounds"] for r in sel])),
            "mean_best_so_far": np.mean([r["best_so_far"] for r in sel], axis=0).tolist(),
            **{f"mean_test_{k}": float(np.mean([r["test"][k] for r in sel])) for k in ("rmse_log", "mape_log_pct", "mape_price_pct")},
            **{f"sd_test_{k}": (float(np.std([r["test"][k] for r in sel], ddof=1)) if len(sel) > 1 else None)
               for k in ("rmse_log", "mape_log_pct", "mape_price_pct")},
        }
    result = {"dataset": a.data.name, "audit": audit, "features": list(FEATURES), "default_params": DEFAULTS,
              "space": {k: list(v) for k, v in SPACE.items()}, "budget_per_method": a.budget, "seeds": a.seeds,
              "dataset_sha256": dataset_digest(a.data), "max_rows": a.max_rows, "threads": a.threads,
              "max_rounds": MAX_ROUNDS, "patience": PATIENCE, "baseline": baseline, "search_summary": summary,
              "method_selected_by_cv": min(summary, key=lambda m: summary[m]["mean_cv_rmse_log"]), "runs": runs,
              "versions": {l.__name__: l.__version__ for l in (pd, np, sklearn, xgb, lgb, optuna)}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({m: {k: v for k, v in s.items() if k != "mean_best_so_far"} for m, s in summary.items()}, indent=2))

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        for m in methods:
            c = np.array([r["best_so_far"] for r in runs if r["method"] == m])
            x = np.arange(1, c.shape[1] + 1)
            plt.plot(x, c.mean(0), label=m)
            plt.fill_between(x, c.mean(0) - c.std(0), c.mean(0) + c.std(0), alpha=0.2)
        plt.xlabel("số lần đánh giá"); plt.ylabel("CV RMSE (log) tốt nhất tới nay"); plt.legend(); plt.tight_layout()
        plt.savefig(a.output.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
