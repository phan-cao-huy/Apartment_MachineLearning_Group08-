# D.5 - Giá rao bán và giá giao dịch thực

**Dữ liệu là giá RAO BÁN.** Không có giá giao dịch nên mô hình ước lượng "giá người bán kỳ vọng", không phải giá chốt.
Cơ cấu nguồn: {'huggingface_vietnam_real_estates': 0.99, 'kaggle_batdongsan_2024': 0.007, 'github_alonhadat_2025': 0.003}. Tin đăng gần như toàn bộ từ một nguồn nên kết luận phản ánh nguồn đó.

1. **Thương lượng**. Cần dữ liệu ghép giá rao và giá chốt để ước lượng hướng và mức chênh.
2. **Chọn mẫu**: chỉ thấy căn đang rao, không thấy căn đã bán nhanh hoặc giao dịch ngoài sàn; tin rao lâu có thể bị lặp lại
   (đã loại trùng gần đúng ở d_enrich.py nhưng không loại hết).
3. **Thông tin thiếu**: tầng, hướng, tuổi nhà, tiện ích tòa nhà không có trong đặc trưng; phần sai số này mô hình không giải thích được.
4. **Độ chính xác vị trí**: mức tọa độ của tập test: n/a (street/ward_mean/district);
   đặc trưng khoảng cách ở mức quận/phường sẽ làm yếu tín hiệu vị trí.

## Số liệu từ tập test (tuần cuối)
- RMSE(log)=0.2411; MAPE(giá)=17.63%; đường cơ sở (trung bình): RMSE(log)=0.2823.
- CV khối không gian: RMSE(log)=0.2694 ± 0.0266.
- Độ lệch trung bình (dự đoán - thực, log) theo ngũ phân vị giá thực: {1: 0.22, 2: 0.032, 3: -0.066, 4: -0.169, 5: -0.385}
  (dấu + ở nhóm giá thấp và dấu - ở nhóm giá cao = co về trung bình).
