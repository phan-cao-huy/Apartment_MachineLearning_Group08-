"""Điểm chạy chung cho D.2–D.5. D.1 dùng notebook nhập dữ liệu."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=("prep", "model", "tune", "eval", "all"), default="all")
    parser.add_argument("--input", type=Path, default=PROCESSED / "hanoi_apt_clean_d1_review.csv")
    parser.add_argument("--geocache", type=Path, default=PROCESSED / "hanoi_osm_street_geocache.csv")
    parser.add_argument("--poi-cache", type=Path, default=PROCESSED / "hanoi_osm_poi_cache.json")
    parser.add_argument("--data", type=Path, help="CSV mô hình, hoặc đích của bước prep")
    parser.add_argument("--no-network", action="store_true")
    parser.add_argument("--allow-fallback-pois", action="store_true")
    args = parser.parse_args()
    steps = ("prep", "model", "tune", "eval") if args.step == "all" else (args.step,)
    data = args.data.resolve() if args.data is not None else None
    if data is None:
        name = "hanoi_apt_d2_review.csv" if "prep" in steps else "hanoi_apt_final.csv"
        data = ROOT / "data" / name

    scripts = {
        "prep": ROOT / "src/d_enrich.py",
        "model": ROOT / "notebooks/run_d3_compare.py",
        "tune": ROOT / "notebooks/run_huy_d.py",
        "eval": ROOT / "notebooks/run_d5_eval.py",
    }
    for step in steps:
        if step == "prep":
            options = [
                "--input", str(args.input.resolve()), "--output", str(data),
                "--geocache", str(args.geocache.resolve()), "--poi-cache", str(args.poi_cache.resolve()),
            ]
            if args.no_network:
                options.append("--no-network")
            if args.allow_fallback_pois:
                options.append("--allow-fallback-pois")
        else:
            options = ["--data", str(data)]
        subprocess.run([sys.executable, "-B", str(scripts[step]), *options], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
