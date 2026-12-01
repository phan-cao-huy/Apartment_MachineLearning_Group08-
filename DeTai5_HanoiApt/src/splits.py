# -*- coding: utf-8 -*-
"""Dùng chung đặc trưng, biến mục tiêu và cách chia cho D.3–D.5.

Tập test giữ bảy ngày cuối theo mốc thời gian trong CSV. GroupKFold
dùng nhóm phường/xã, gộp các nhóm chồng lấn nếu phải dự phòng cấp quận.
"""
import hashlib
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

FEATURES = (
    "area_m2", "bedrooms", "bathrooms", "has_red_book", "interior_level",
    "lat", "lon", "dist_center_km", "dist_metro_km", "dist_school_km", "dist_park_km",
)
TARGET = "log_price_m2"
LEGACY_TIME_BASIS = "legacy_unverified"


def hanoi_times(values):
    """Parse source dates on a common Hanoi clock, preserving sub-day precision."""
    # Naive timestamps in the project's sources are local Hanoi times.
    strings = values.astype("string").str.strip()
    has_offset = strings.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", case=False, na=False)
    dates = pd.to_datetime(strings.where(~has_offset), format="mixed", errors="coerce")
    if has_offset.any():
        dates.loc[has_offset] = pd.to_datetime(
            strings.loc[has_offset], format="mixed", errors="coerce", utc=True
        ).dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)
    return dates


def load_hanoi(path):
    """Đọc hanoi_apt_final.csv và kiểm tra các điều kiện tối thiểu."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    need = {"collected_at", "price_per_m2", "District", "ward_2025", "source", *FEATURES}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột: {sorted(missing)}")
    df["collected_at"] = hanoi_times(df["collected_at"])
    if df.empty or df["collected_at"].isna().any():
        raise ValueError("Dữ liệu rỗng hoặc có thời điểm không hợp lệ.")
    if "time_basis" not in df:
        df["time_basis"] = LEGACY_TIME_BASIS
    times = df["time_basis"].fillna(LEGACY_TIME_BASIS)
    if times.nunique() != 1:
        raise ValueError("Tập đánh giá phải dùng cùng một loại thời điểm cho mọi tin.")
    df["time_basis"] = times
    price = pd.to_numeric(df["price_per_m2"], errors="coerce").to_numpy(dtype=float)
    area = pd.to_numeric(df["area_m2"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(price).all() or (price <= 0).any() or not np.isfinite(area).all() or (area <= 0).any():
        raise ValueError("Có giá không dương/không hữu hạn: chạy lại d_enrich.py (bước làm sạch).")
    df[TARGET] = np.log(price)
    return df.reset_index(drop=True)


def to_xy(part):
    X = part[list(FEATURES)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan
    return X, part[TARGET].to_numpy(dtype=float)


def metrics(y, pred):
    error = pred - y
    return {
        "rmse_log": float(np.sqrt(np.mean(error**2))),
        "mape_log_pct": float(100 * np.mean(np.abs(error) / np.maximum(np.abs(y), np.finfo(float).eps))),
        "mape_price_pct": float(100 * np.mean(np.abs(np.expm1(error)))),
    }


def split_temporal_test(df, time_col="collected_at", test_days=7):
    """Tập kiểm tra = `test_days` ngày cuối theo thời điểm thu thập (kiểm tra ngoài thời gian)."""
    df_sorted = df.dropna(subset=[time_col]).copy()
    df_sorted[time_col] = hanoi_times(df_sorted[time_col])
    if test_days <= 0 or df_sorted[time_col].isna().any():
        raise ValueError("Cửa sổ test và thời điểm phải hợp lệ.")
    anchor = df_sorted[time_col].max()
    if time_col == "collected_at" and "holdout_anchor_at" in df_sorted and not df_sorted.empty:
        recorded = hanoi_times(df_sorted["holdout_anchor_at"].drop_duplicates())
        if len(recorded) != 1 or pd.isna(recorded.iloc[0]) or recorded.iloc[0] < anchor:
            raise ValueError("holdout_anchor_at phải là một mốc hợp lệ sau các tin được giữ.")
        anchor = recorded.iloc[0]
    cutoff_date = anchor - pd.Timedelta(days=test_days)
    test_mask = df_sorted[time_col] > cutoff_date
    return df_sorted[~test_mask].reset_index(drop=True), df_sorted[test_mask].reset_index(drop=True)


class SpatialBlockCV:
    """GroupKFold theo khối không gian: phường/xã (ward_2025), thiếu thì dùng quận; khối < min_block_rows gộp vào quận."""

    def __init__(self, n_splits=5, group_col="ward_2025", fallback_col="District", min_block_rows=30):
        self.n_splits = n_splits
        self.group_col = group_col
        self.fallback_col = fallback_col
        self.min_block_rows = min_block_rows
        self.gkf = GroupKFold(n_splits=n_splits)

    def build_groups(self, df):
        ward = df[self.group_col].astype("string").str.strip().str.casefold()
        ward = ward.mask(ward.isin(["", "nan", "none", "<na>"]))
        district = (df[self.fallback_col].astype("string").fillna("unknown").str.strip().str.casefold()
                    if self.fallback_col in df else pd.Series("unknown", index=df.index))
        small = ward.map(ward.value_counts()).fillna(0) < self.min_block_rows
        fallback = ward.isna() | small
        coarse = set(district[fallback])
        groups = ("WARD_" + ward).fillna("UNKNOWN_WARD").to_numpy(dtype=object)
        # A district-level fallback covers every ward in that district. If a
        # verified new ward crosses old districts, merge the overlapping blocks.
        parent = {}

        def root(key):
            parent.setdefault(key, key)
            while parent[key] != key:
                key = parent[key]
            return key

        pairs = pd.DataFrame({"ward": ward, "district": district})
        for w, d in pairs.dropna().drop_duplicates().itertuples(index=False):
            if d in coarse:
                left, right = sorted((root("WARD_" + w), root("DISTRICT_" + d)))
                parent[right] = left
        for i, d in enumerate(district):
            groups[i] = root("DISTRICT_" + d) if d in coarse else root(groups[i])
        return groups

    def split(self, X, y=None, groups=None):
        if groups is None:
            if isinstance(X, pd.DataFrame) and self.group_col in X.columns:
                groups = self.build_groups(X)
            else:
                raise ValueError(f"Cần truyền groups hoặc DataFrame có cột '{self.group_col}'.")
        return self.gkf.split(X, y, groups=groups)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


def prepare_hanoi_splits(df, time_col="collected_at", group_col="ward_2025", fallback_col="District",
                         test_days=7, n_splits=5):
    train_val_df, test_df = split_temporal_test(df, time_col=time_col, test_days=test_days)
    if train_val_df.empty or test_df.empty:
        raise ValueError("Cần có dữ liệu trước và trong cửa sổ test.")
    cv = SpatialBlockCV(n_splits=n_splits, group_col=group_col, fallback_col=fallback_col)
    groups = cv.build_groups(train_val_df)
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f"Cần ít nhất {n_splits} khối không gian độc lập để chạy CV.")
    folds = list(cv.split(train_val_df, groups=groups))
    return train_val_df, test_df, folds


def _norm_title(s):
    s = "" if pd.isna(s) else str(s).lower()
    s = re.sub(r"\d[\d\.\s\*]{6,}", "", s)
    return re.sub(r"\s+", " ", s).strip()


def audit_split(train, test, folds, groups=None):
    """Số liệu kiểm toán để đưa vào báo cáo."""
    tt = set(train["Title"].map(_norm_title)) - {""} if "Title" in train.columns else set()
    leak = float(test["Title"].map(_norm_title).isin(tt).mean()) if "Title" in test.columns else None
    out = {
        "train_rows": len(train), "test_rows": len(test),
        "test_dates": [str(test["collected_at"].min().date()), str(test["collected_at"].max().date())],
        "time_basis": str(test["time_basis"].iloc[0]) if "time_basis" in test else LEGACY_TIME_BASIS,
        "fold_validation_rows": [len(v) for _, v in folds],
        "fold_validation_sha256": [hashlib.sha256(np.asarray(v, dtype="<i8").tobytes()).hexdigest()
                                   for _, v in folds],
        "test_title_seen_in_train_share": leak,
    }
    if groups is not None:
        g = pd.Series(groups)
        out["n_blocks"] = int(g.nunique())
        out["share_rows_in_district_level_blocks"] = float(g.str.startswith("DISTRICT_").mean())
    if "ward_2025" in train.columns:
        out["share_rows_with_ward_2025"] = float(train["ward_2025"].notna().mean())
    return out


def dataset_digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
