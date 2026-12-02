# D.5 - Giá rao bán và giá giao dịch thực

**Dữ liệu là giá RAO BÁN.** Không có giá giao dịch nên mô hình ước lượng "giá người bán kỳ vọng", không phải giá chốt.
Cơ cấu nguồn: {'huggingface_vietnam_real_estates': 0.984, 'kaggle_batdongsan_2024': 0.016}. Tin đăng gần như toàn bộ từ một nguồn nên kết luận phản ánh nguồn đó.

1. **Thương lượng**. Cần dữ liệu ghép giá rao và giá chốt để ước lượng hướng và mức chênh.
2. **Chọn mẫu**: chỉ thấy căn đang rao, không thấy căn đã bán nhanh hoặc giao dịch ngoài sàn; tin rao lâu có thể bị lặp lại
   (đã loại trùng gần đúng ở d_enrich.py nhưng không loại hết).
3. **Thông tin thiếu**: tầng, hướng, tuổi nhà, tiện ích tòa nhà không có trong đặc trưng; phần sai số này mô hình không giải thích được.
4. **Độ chính xác vị trí**: mức tọa độ của tập test: {'district': 2015, 'osm_street_approx': 1569, 'ward_mean': 136} (street/ward_mean/district);
   đặc trưng khoảng cách ở mức quận/phường sẽ làm yếu tín hiệu vị trí.

## Số liệu từ tập test (tuần cuối)
- RMSE(log)=0.2335; MAPE(giá)=15.83%; đường cơ sở (trung bình): RMSE(log)=0.3002.
- CV khối không gian: RMSE(log)=0.2787 ± 0.0310.
- Độ lệch trung bình (dự đoán - thực, log) theo ngũ phân vị giá thực: {1: 0.142, 2: -0.004, 3: -0.074, 4: -0.134, 5: -0.343}
  (dấu + ở nhóm giá thấp và dấu - ở nhóm giá cao = co về trung bình).
