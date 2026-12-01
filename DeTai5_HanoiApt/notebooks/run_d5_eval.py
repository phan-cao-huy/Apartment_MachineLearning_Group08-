# -*- coding: utf-8 -*-
"""D.5: đánh giá XGBoost chọn theo D.4 trên cùng dữ liệu và cách chia.

Xuất JSON, TreeSHAP, PDP và ghi chú chênh lệch giá rao với giá giao dịch.
Cần kết quả D.4 khớp dữ liệu. --use-defaults chạy cấu hình tham chiếu.
Biểu đồ dùng matplotlib.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "src", HERE.parent):
    sys.path.insert(0, str(_p))
from splits import FEATURES, SpatialBlockCV, audit_split, dataset_digest, load_hanoi, prepare_hanoi_splits, to_xy  # noqa: E402
from run_huy_d import DEFAULTS, Evaluator, MAX_ROUNDS, PATIENCE, metrics, xgb_params  # noqa: E402


def best_params(path, digest, audit, max_rows):
    if path is None:
        return dict(DEFAULTS), 42, "default"
    res = json.loads(path.read_text(encoding="utf-8"))
    if (res.get("dataset_sha256") != digest or res.get("features") != list(FEATURES)
            or res.get("audit") != audit or res.get("max_rows") != max_rows):
        raise ValueError("Kết quả D.4 phải dùng cùng dữ liệu, cấu hình lấy mẫu và cách chia tập.")
    method = res["method_selected_by_cv"]
    run = min((r for r in res["runs"] if r["method"] == method), key=lambda r: r["best"]["cv_rmse_log"])
    print(f"Tham số từ D.4: phương pháp={run['method']} seed={run['seed']} CV RMSE={run['best']['cv_rmse_log']:.4f}")
    return run["best"]["params"], run["seed"], method


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE.parent / "data/hanoi_apt_final.csv")
    ap.add_argument("--params", type=Path, default=HERE.parent / "artifacts/tables/d4_search_results.json")
    ap.add_argument("--outdir", type=Path, default=HERE.parent / "artifacts/d5")
    ap.add_argument("--use-defaults", action="store_true", help="đánh giá cấu hình tham chiếu thay cho kết quả D.4")
    ap.add_argument("--shap-rows", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-rows", type=int, default=None)
    a = ap.parse_args()
    if min(a.threads, a.shap_rows) < 1 or (a.max_rows is not None and a.max_rows < 1):
        ap.error("threads, shap-rows và max-rows phải dương.")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        ap.error(f'Thiếu thư viện {exc.name} để xuất biểu đồ. Chạy "{sys.executable}" -m pip install matplotlib')
    a.outdir.mkdir(parents=True, exist_ok=True)

    df = load_hanoi(a.data)
    if a.max_rows and a.max_rows < len(df):
        df = df.sample(a.max_rows, random_state=0).sort_index().reset_index(drop=True)
    train, test, folds = prepare_hanoi_splits(df)
    groups = SpatialBlockCV().build_groups(train)
    audit = audit_split(train, test, folds, groups)
    print("Kiểm toán:", json.dumps(audit, ensure_ascii=False))
    X, y = to_xy(train)
    Xt, yt = to_xy(test)
    digest = dataset_digest(a.data)
    params, seed, method = best_params(None if a.use_defaults else a.params, digest, audit, a.max_rows)

    # ---- (1) CV khối không gian: fit trên 85% khối train, dừng sớm trên 15% khối còn lại, chấm trên fold ----
    ev = Evaluator(X, y, groups, folds, a.threads)
    fold_rows, rounds = [], []
    for k, (dfit, des, dval, yva, *_rest) in enumerate(ev.parts):
        m = xgb.train(xgb_params(params, seed, a.threads), dfit, MAX_ROUNDS, evals=[(des, "es")],
                      early_stopping_rounds=PATIENCE, verbose_eval=False)
        fold_rows.append(metrics(yva, m.predict(dval, iteration_range=(0, m.best_iteration + 1))))
        rounds.append(m.best_iteration + 1)
        print(f"  fold {k + 1}: RMSE(log)={fold_rows[-1]['rmse_log']:.4f}  MAPE(giá)={fold_rows[-1]['mape_price_pct']:.2f}%")
    cv = {k: [float(np.mean([r[k] for r in fold_rows])), float(np.std([r[k] for r in fold_rows], ddof=1))] for k in fold_rows[0]}

    # ---- (2) test tuần cuối ----
    final = xgb.train(xgb_params(params, seed, a.threads), xgb.DMatrix(X, label=y, nthread=a.threads), int(np.median(rounds)))
    pred = final.predict(xgb.DMatrix(Xt, nthread=a.threads))
    test_m = metrics(yt, pred)
    base_m = metrics(yt, y.mean())
    print(f"  TEST (tuần cuối, {len(yt)} tin): RMSE(log)={test_m['rmse_log']:.4f} | MAPE(log)={test_m['mape_log_pct']:.2f}% | "
          f"MAPE(giá)={test_m['mape_price_pct']:.2f}% | đường cơ sở trung bình: RMSE={base_m['rmse_log']:.4f}")

    # ---- (3) sai số theo quận / mức giá / mức chính xác tọa độ (phục vụ thảo luận) ----
    t = test.copy()
    t["pred"], t["err"] = pred, pred - yt
    t["ape"] = np.abs(np.expm1(t["err"]))
    by_district = (t.groupby("District").agg(n=("ape", "size"), mape_price_pct=("ape", lambda s: 100 * s.mean()),
                                              bias_log=("err", "mean")).query("n >= 30").sort_values("mape_price_pct"))
    t["price_quintile"] = pd.qcut(t["log_price_m2"], 5, labels=False, duplicates="drop") + 1
    by_q = t.groupby("price_quintile").agg(n=("err", "size"), bias_log=("err", "mean"), mape_price_pct=("ape", lambda s: 100 * s.mean()))
    by_geo = t.groupby("geo_level").agg(n=("err", "size"), mape_price_pct=("ape", lambda s: 100 * s.mean())) if "geo_level" in t else None

    # ---- (4) SHAP ----
    idx = np.random.default_rng(0).choice(len(Xt), min(a.shap_rows, len(Xt)), replace=False)
    # XGBoost tính TreeSHAP chính xác trong pred_contribs. Cột cuối là mức tham chiếu.
    sv = final.predict(xgb.DMatrix(Xt[idx], nthread=a.threads), pred_contribs=True)[:, :-1]
    mean_abs = np.abs(sv).mean(0)
    order = np.argsort(mean_abs)[::-1]
    shap_table = {FEATURES[i]: float(mean_abs[i]) for i in order}
    fig, axes = plt.subplots(figsize=(8, 5))
    axes.barh([FEATURES[i] for i in order[::-1]], mean_abs[order[::-1]])
    axes.set_xlabel("Trung bình |SHAP| trên thang log(giá/m²)")
    fig.tight_layout()
    fig.savefig(a.outdir / "d5_shap_summary.png", dpi=200)
    plt.close(fig)

    # ---- (5) PDP một biến cho 4 đặc trưng quan trọng nhất ----
    top = [FEATURES[i] for i in order if np.unique(Xt[np.isfinite(Xt[:, i]), i]).size > 1][:4]
    base = Xt[np.random.default_rng(1).choice(len(Xt), min(1000, len(Xt)), replace=False)].copy()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax in axes.ravel()[len(top):]:
        ax.set_visible(False)
    pdp = {}
    for ax, name in zip(axes.ravel(), top):
        j = FEATURES.index(name)
        grid = np.unique(np.nanpercentile(Xt[:, j], np.linspace(5, 95, 20)))
        vals = []
        for g in grid:
            tmp = base.copy(); tmp[:, j] = g
            vals.append(float(final.predict(xgb.DMatrix(tmp, nthread=a.threads)).mean()))
        pdp[name] = {"grid": grid.tolist(), "mean_log_price": vals}
        ax.plot(grid, vals); ax.set_xlabel(name); ax.set_ylabel("log(giá/m²) trung bình")
    plt.suptitle("Đồ thị phụ thuộc riêng phần (PDP)"); plt.tight_layout(); plt.savefig(a.outdir / "d5_pdp.png", dpi=200); plt.close()

    # ---- (6) ghi chú lệch giá rao bán vs giá giao dịch (số liệu lấy từ dữ liệu; phần định lượng chiết khấu cần nguồn) ----
    src = df["source"].value_counts(normalize=True).round(3).to_dict()
    notes = f"""# D.5 - Giá rao bán và giá giao dịch thực

**Dữ liệu là giá RAO BÁN.** Không có giá giao dịch nên mô hình ước lượng "giá người bán kỳ vọng", không phải giá chốt.
Cơ cấu nguồn: {src}. Tin đăng gần như toàn bộ từ một nguồn nên kết luận phản ánh nguồn đó.

1. **Thương lượng**. Cần dữ liệu ghép giá rao và giá chốt để ước lượng hướng và mức chênh.
2. **Chọn mẫu**: chỉ thấy căn đang rao, không thấy căn đã bán nhanh hoặc giao dịch ngoài sàn; tin rao lâu có thể bị lặp lại
   (đã loại trùng gần đúng ở d_enrich.py nhưng không loại hết).
3. **Thông tin thiếu**: tầng, hướng, tuổi nhà, tiện ích tòa nhà không có trong đặc trưng; phần sai số này mô hình không giải thích được.
4. **Độ chính xác vị trí**: mức tọa độ của tập test: {by_geo.to_dict()['n'] if by_geo is not None else 'n/a'} (street/ward_mean/district);
   đặc trưng khoảng cách ở mức quận/phường sẽ làm yếu tín hiệu vị trí.

## Số liệu từ tập test (tuần cuối)
- RMSE(log)={test_m['rmse_log']:.4f}; MAPE(giá)={test_m['mape_price_pct']:.2f}%; đường cơ sở (trung bình): RMSE(log)={base_m['rmse_log']:.4f}.
- CV khối không gian: RMSE(log)={cv['rmse_log'][0]:.4f} ± {cv['rmse_log'][1]:.4f}.
- Độ lệch trung bình (dự đoán - thực, log) theo ngũ phân vị giá thực: {by_q['bias_log'].round(3).to_dict()}
  (dấu + ở nhóm giá thấp và dấu - ở nhóm giá cao = co về trung bình).
"""
    (a.outdir / "d5_bias_notes.md").write_text(notes, encoding="utf-8")

    out = {"audit": audit, "dataset_sha256": digest, "params": params, "seed": seed, "method": method,
           "cv_scores_reuse_search_folds": method != "default",
           "cv_spatial_block": {"folds": fold_rows, "mean_sd": cv, "rounds": rounds},
           "test_last_week": test_m, "baseline_mean_log_price": base_m, "shap_mean_abs": shap_table, "pdp": pdp,
           "test_by_district": by_district.reset_index().to_dict("records"),
           "test_by_price_quintile": by_q.reset_index().to_dict("records"),
           "test_by_geo_level": by_geo.reset_index().to_dict("records") if by_geo is not None else None}
    (a.outdir / "d5_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SHAP |trung bình|:", {k: round(v, 4) for k, v in shap_table.items()})
    print("Đã lưu vào", a.outdir)


if __name__ == "__main__":
    main()
