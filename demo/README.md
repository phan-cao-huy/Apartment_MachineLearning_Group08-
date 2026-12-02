# Demo Định giá Chung cư Hà Nội (Đề tài 5)

Thư mục `demo/` được đóng gói **độc lập hoàn toàn** cho sản phẩm định giá chung cư tại Hà Nội:
- **Đầu vào:** Hỗ trợ nhiều định dạng thực tế: câu văn tin rao (không cần giá; tự tách bỏ giá/SĐT/hashtag nếu có), bảng thông số `Key: Value` nhiều dòng copy từ web BĐS, bài đăng Facebook/Zalo có emoji & viết tắt (`2N-2WC`, `2PN1VS`, `80M`, `HBT`, `sđcc`, `full đồ`), tin tiếng Việt không dấu, hoặc ghim trực tiếp trên bản đồ OpenStreetMap.
- **Đầu ra:** Đơn giá dự báo (**triệu VNĐ/m²**), tổng giá trị căn hộ (**tỷ VNĐ**), khoảng giá tham khảo (**P15–P85**), bảng đối chiếu **9 mô hình**, diễn giải **TreeSHAP** cho từng căn và **6 tin rao tương đồng gần nhất**.

## Cấu trúc thư mục `demo/`

```text
demo/
├── app.py                   # API FastAPI + phục vụ giao diện web
├── requirements.txt         # Thư viện Python cần thiết
├── static/
│   └── index.html           # Giao diện web + bản đồ tương tác Leaflet OSM
├── core/
│   ├── cart.py              # CART tự cài (A.1)
│   ├── forest.py            # Bagging & Random Forest tự cài (A.2)
│   ├── ensemble_boosting.py # AdaBoost & Gradient Boosting tự cài (A.3)
│   ├── xgb_custom.py        # XGBoost bậc hai tự cài (A.4)
│   ├── ward_table_2025.py   # Bảng ánh xạ phường/xã Hà Nội 2025
│   ├── splits.py            # Chuẩn đặc trưng & hàm đánh giá
│   ├── d_enrich.py          # Haversine, tọa độ quận Hà Nội & tách phường
│   ├── listing_parser.py    # NLP trích xuất thông số & địa chỉ từ tin rao
│   ├── geo_features.py      # Định vị OSM (cache + Nominatim) & BallTree POI
│   ├── valuation_models.py  # HedonicOLSModel & ValuationService
│   └── train_demo_models.py # Script huấn luyện lại mô hình (khi có dữ liệu mới)
├── data/
│   ├── hanoi_osm_poi_cache.json        # 52 ga Metro, 1.970 trường học, 828 công viên OSM
│   ├── hanoi_osm_street_geocache.csv   # 1.948 địa chỉ/dự án Hà Nội đã định vị
│   ├── street_gazetteer.csv            # 1.907 tuyến đường/địa chỉ chuẩn hóa từ dữ liệu Hà Nội
│   ├── ward_centroids.json             # 220 tâm phường/xã
│   └── comparables.csv.gz              # Chỉ mục tin rao gần đây để đối chiếu
└── models/
    ├── models_bundle.joblib            # Gói 9 mô hình đã huấn luyện sẵn
    └── metadata.json                   # Chỉ số đánh giá trên tập kiểm tra tuần cuối
```

## Cài đặt & Chạy nhanh

Trong thư mục `demo/`:

```bash
pip install -r requirements.txt
python -B -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Sau đó mở trình duyệt tại: `http://127.0.0.1:8000`.

## Tóm tắt kết quả các mô hình (trên tập kiểm tra tuần cuối, hiệu chỉnh trọng số thời gian 2026)

| Mô hình | Nhóm | RMSE (log) | MAPE giá |
| :--- | :--- | :---: | :---: |
| **Ensemble Tổ hợp (`0.45 LightGBM + 0.45 XGBoost + 0.10 RF`)** | Tổ hợp | `0.1782` | **`12.07%`** |
| LightGBM (Thư viện) | Thư viện | `0.1779` | `12.09%` |
| XGBoost (Thư viện) | Thư viện | `0.1792` | `12.07%` |
| Gradient Boosting (`HistGradientBoostingRegressor`) | Thư viện | `0.1833` | `12.80%` |
| Random Forest (`sklearn`) | Thư viện | `0.1875` | `12.90%` |
| RF tự cài (`core/forest.py`, 10k tin gần nhất) | Tự cài | `0.1994` | `14.32%` |
| XGBoost tự cài (`core/xgb_custom.py`, 10k tin gần nhất) | Tự cài | `0.2044` | `15.00%` |
| GB Huber tự cài (`core/ensemble_boosting.py`, 10k tin gần nhất) | Tự cài | `0.2107` | `15.49%` |
| Hedonic OLS (Baseline D.3) | Baseline | `0.2456` | `17.94%` |

## Huấn luyện lại mô hình (tùy chọn)

Nếu muốn huấn luyện lại `models_bundle.joblib` từ bộ dữ liệu đầy đủ:

```bash
python -B core/train_demo_models.py --data ../DeTai5_HanoiApt/data/hanoi_apt_d2_review.csv
```
